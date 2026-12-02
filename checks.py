"""Recompute the pooled run-1 statistics of ML-QuantBench from the raw per-variant results and assert them against the
values of the published run (CPU only, about 1-2 minutes). figures.py uses the same functions.

  python checks.py RESULTS_DIR [--log QB_LOG] [--data data] [--print]

RESULTS_DIR holds the per-variant parquets + meta.json written by run_audit.sh (results_raw/ by default). The run log
defaults to RESULTS_DIR/../qb.log; without it the log-derived checks (bits per weight, BOS, KV-cache dtype, kernels) are
skipped. --print lists every value without asserting. Check names: A reproduction of the per-variant tables, B levels
and gaps, C calibration contrasts, D GGUF comparison, E language tail, F accuracy, G controls. Bootstraps are seeded,
so a rerun on the same files gives identical numbers. Run-1 variants only: follow-up variants (tagged @..., -dq) are
ignored here and analysed by `analyze.py --pooled`.

Conventions:
  KL_l        sum over the language's BF16 samples of (logp_bf16 - logp_quant) / response tokens (as analyze.py)
  non-en KL   equal-weight mean of the 29 per-language KLs
  geo-gap     geometric mean over the 29 non-English languages of KL_l / KL_en
  DiD(A, B)   geo-gap(A) / geo-gap(B): > 1 means A penalises non-English relatively more than B
  CIs         95% percentile, 2,000 resamples, paired across checkpoints, stratified by language, resampling
              prompts (both samples of a prompt move together)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE
sys.path.insert(0, str(EXP))
from langs import CODES  # noqa: E402

B, SEED = 2000, 20261201
NON = list(range(1, 30))            # CODES[0] == "en"
CORE = CODES[1:20]                  # ML-SpecBench languages other than English (same prompt mix as English)
REFS = {"qwen38": "qwen38-bf16", "gemma4": "gemma4-bf16"}
VLLM_Q = {"qwen38": ["qwen38-fp8", "qwen38-unsloth-nvfp4", "qwen38-cyankiwi-awq", "qwen38-radixark-nvfp4",
                     "qwen38-nvidia-nvfp4"],
          "gemma4": ["gemma4-nvidia-nvfp4", "gemma4-cyankiwi-awq", "gemma4-redhat-nvfp4", "gemma4-redhat-fp8"]}
GGUF_Q = {"qwen38": ["qwen38-unsloth-udq4km", "qwen38-unsloth-udq4kxl"],
          "gemma4": ["gemma4-unsloth-udq4km", "gemma4-unsloth-udq4kxl"]}
REF_OF = {v: REFS[b] for b, vs in VLLM_Q.items() for v in vs}
REF_OF.update({v: f"{b}-gguf-bf16" for b, vs in GGUF_Q.items() for v in vs})
REF_OF.update({f"{b}-gguf-bf16": REFS[b] for b in REFS})          # engine control: llama.cpp BF16 vs vLLM BF16
QUANT = [v for b in REFS for v in VLLM_Q[b] + GGUF_Q[b]]         # the 13 quantized checkpoints
BENCHES = ["belebele", "gmmlu_lite", "include", "mgsm"]

RESULTS = []


def check(name, value, expect=None, tol=None):
    """Record a value; assert |value - expect| <= tol unless --print."""
    RESULTS.append((name, value, expect, tol))


def spearman(a, b):
    return float(pd.Series(np.asarray(a, float)).rank().corr(pd.Series(np.asarray(b, float)).rank()))


def pct(x):
    return np.percentile(x[1:], [2.5, 97.5])


# ----------------------------------------------------------------------------------------------------------- loading
LEGACY_GROUPS = {  # the run-1 per-variant tables (run_audit.sh): reference and variants, in table order
    "qwen38": ("qwen38-bf16", VLLM_Q["qwen38"] + ["qwen38-gguf-bf16"]),
    "qwen38_gguf": ("qwen38-gguf-bf16", GGUF_Q["qwen38"]),
    "gemma4": ("gemma4-bf16", VLLM_Q["gemma4"] + ["gemma4-gguf-bf16"]),
    "gemma4_gguf": ("gemma4-gguf-bf16", GGUF_Q["gemma4"]),
}
_STATE = {"results": None, "legacy": {}}


def legacy_summary(rep):
    """summary.json of run 1's per-variant table `rep`, as `analyze.py --legacy-ci` writes it, computed in memory from
    the results directory passed to load_seq (per-language accuracy CIs resample items)."""
    if rep not in _STATE["legacy"]:
        import analyze
        ref, variants = LEGACY_GROUPS[rep]
        per = {v: analyze.analyze_legacy(_STATE["results"], ref, v) for v in variants}
        summ = {v: analyze.summarize_variant(per[v]) for v in variants}
        _STATE["legacy"][rep] = json.loads(json.dumps(analyze.jsonable(
            {"ref": ref, "summary": summ, "per_language": per})))
    return _STATE["legacy"][rep]


def load_seq(results, run1_only=True):
    """per variant: DataFrame indexed by sequence id with lang, set, sum of logprobs, tokens, top-1 hits. By default
    run-1 variant names only (VARIANTS of variants.py, no tag), and `results` becomes the directory the run-1 tables
    are computed from."""
    import variants as VS
    if run1_only:
        _STATE["results"], _STATE["legacy"] = Path(results), {}
    out = {}
    for d in sorted(p for p in results.iterdir() if (p / "score.parquet").exists()
                    and (p.name in VS.VARIANTS or not run1_only)):
        s = pd.read_parquet(d / "score.parquet")
        slp, n, t1 = [], [], []
        for lp, top in zip(s.logprobs, s.top1):
            lp = np.asarray(lp, float)
            ok = np.isfinite(lp)
            slp.append(lp[ok].sum()); n.append(int(ok.sum())); t1.append(int(np.asarray(top, bool)[ok].sum()))
        out[d.name] = pd.DataFrame({"lang": s.lang.values, "set": s.set.values, "slp": slp, "n": n, "top1": t1},
                                   index=s.id.values)
    return out


def own_weights(S, ref, rng):
    """Prompt-cluster bootstrap weights per language: list of (row ids, W[(B+1), nseq]); row 0 = point estimate."""
    r = S[ref]
    own = r[r.set == "own"]
    out = []
    for lang in CODES:
        ids = own.index[own.lang == lang]
        cl = np.array([i.rsplit("#", 1)[0] for i in ids])
        uniq = np.unique(cl)
        pick = rng.integers(0, len(uniq), (B, len(uniq)))
        W = np.zeros((B, len(ids)))
        for c, u in enumerate(uniq):
            W[:, cl == u] += (pick == c).sum(1)[:, None]
        out.append((ids, np.vstack([np.ones(len(ids)), W])))
    return out


def kl_boot(S, variants, weights):
    """(B+1, 30) per-language KL for each variant; every variant uses the same resamples (paired)."""
    K = {}
    for v in variants:
        ref = REF_OF[v]
        M = np.zeros((B + 1, 30))
        for j, (ids, W) in enumerate(weights):
            d = S[ref].loc[ids].slp.values - S[v].loc[ids].slp.values
            n = S[ref].loc[ids].n.values.astype(float)
            M[:, j] = (W @ d) / (W @ n)
        K[v] = M
    return K


def geo_gap(M):
    return np.exp(np.log(np.clip(M[:, NON], 1e-12, None)).mean(1) - np.log(np.clip(M[:, 0], 1e-12, None)))


# ------------------------------------------------------------------------------------------------------------ checks
def sec_reproduce(S):
    """the per-variant tables (analyze.py --legacy-ci) agree with a direct recomputation from the parquets."""
    n = 0
    for rep in ["qwen38", "qwen38_gguf", "gemma4", "gemma4_gguf"]:
        sj = legacy_summary(rep)
        ref = sj["ref"]
        for v, pl in sj["per_language"].items():
            r = S[ref]
            q = S[v].loc[r.index]
            assert (q.n.values == r.n.values).all(), f"token counts differ for {v}"
            for st, key in (("own", "kl_own"), ("ref", "dnll_rel")):
                m = r.set == st
                g = pd.DataFrame({"lang": r.lang[m], "d": (r.slp - q.slp)[m], "n": r.n[m], "nll": -r.slp[m]})
                a = g.groupby("lang").sum()
                val = a.d / (a.n if st == "own" else a.nll / 100)
                for lang, row in pl.items():
                    if key in row:
                        assert abs(row[key][0] - val[lang]) < 1e-7, (rep, v, lang, key)
                        n += 1
    check("A.summary_cells_reproduced", n, 900, 0)


def sec_levels(S, K):
    for v in QUANT:
        M = K[v]
        check(f"B.kl_en_x1000.{v}", M[0, 0] * 1000)
        check(f"B.kl_nonen_x1000.{v}", M[0, NON].mean() * 1000)
        g = geo_gap(M)
        check(f"B.geo_gap.{v}", g[0]); check(f"B.geo_gap_lo.{v}", pct(g)[0]); check(f"B.geo_gap_hi.{v}", pct(g)[1])


def sec_did(K):
    def did(a, b, tag):
        d = geo_gap(K[a]) / geo_gap(K[b])
        en = K[a][:, 0] / K[b][:, 0]
        non = K[a][:, NON].mean(1) / K[b][:, NON].mean(1)
        for nm, x in (("did", d), ("ratio_en", en), ("ratio_nonen", non)):
            check(f"C.{tag}.{nm}", x[0]); check(f"C.{tag}.{nm}_lo", pct(x)[0]); check(f"C.{tag}.{nm}_hi", pct(x)[1])
    did("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4", "gemma_redhat_vs_nvidia")
    did("qwen38-radixark-nvfp4", "qwen38-nvidia-nvfp4", "qwen_radixark_vs_nvidia")
    did("qwen38-unsloth-nvfp4", "qwen38-nvidia-nvfp4", "qwen_unsloth_vs_nvidia")
    did("qwen38-fp8", "qwen38-nvidia-nvfp4", "qwen_fp8_vs_nvidia")
    did("gemma4-redhat-fp8", "gemma4-nvidia-nvfp4", "gemma_fp8_vs_nvidia")
    did("gemma4-unsloth-udq4km", "gemma4-nvidia-nvfp4", "gemma_udq4km_vs_nvidia")
    # nvidia-Qwen calibration languages (de/es/fr/ja/zh; it is not audited) vs the other non-English languages
    idx = {l: i for i, l in enumerate(CODES)}
    cal = [idx[l] for l in ["de", "es", "fr", "ja", "zh"]]
    oth = [i for l, i in idx.items() if l not in ("en", "de", "es", "fr", "ja", "zh")]
    r = K["qwen38-radixark-nvfp4"] / K["qwen38-nvidia-nvfp4"]
    gm = lambda cols: np.exp(np.log(r[:, cols]).mean(1))
    x = gm(cal) / gm(oth)
    check("C.qwen_calib_langs_did", x[0]); check("C.qwen_calib_langs_did_lo", pct(x)[0])
    check("C.qwen_calib_langs_did_hi", pct(x)[1])


def sec_gguf(K, log):
    """GGUF Q4_K vs vLLM 4-bit checkpoints: KL at similar bits per weight."""
    gib, bpw, params = {}, {}, {}
    if log and log.exists():
        cur = None
        for line in log.open(errors="replace"):
            m = re.match(r"=== \[.*\] run (\S+)", line)
            if m:
                cur = m.group(1); continue
            m = re.search(r"Model loading took ([\d.]+) GiB", line)
            if m and cur not in gib:
                gib[cur] = float(m.group(1))
            m = re.search(r"file size\s*=\s*([\d.]+) GiB \(([\d.]+) BPW\)", line)
            if m and cur not in gib:
                gib[cur], bpw[cur] = float(m.group(1)), float(m.group(2))
            m = re.search(r"model params\s*=\s*([\d.]+) B", line)
            if m:
                params[cur.split("-")[0]] = float(m.group(1))
        for v in QUANT:
            if v not in bpw and v in gib:     # vLLM: loaded weight memory over the text model's parameter count
                bpw[v] = gib[v] * 8 * 2 ** 30 / (params[v.split("-")[0]] * 1e9)
            check(f"D.bpw.{v}", bpw.get(v, float("nan")))
    for base, q4, others in (("qwen38", "qwen38-unsloth-udq4kxl", ["qwen38-nvidia-nvfp4", "qwen38-cyankiwi-awq",
                                                                  "qwen38-unsloth-nvfp4", "qwen38-fp8"]),
                             ("gemma4", "gemma4-unsloth-udq4kxl", ["gemma4-nvidia-nvfp4", "gemma4-cyankiwi-awq",
                                                                  "gemma4-redhat-nvfp4", "gemma4-redhat-fp8"])):
        for o in others:
            x = K[o][:, NON].mean(1) / K[q4][:, NON].mean(1)
            check(f"D.kl_ratio.{o}_over_{q4}", x[0]); check(f"D.kl_ratio_lo.{o}_over_{q4}", pct(x)[0])
            check(f"D.kl_ratio_hi.{o}_over_{q4}", pct(x)[1])


def sec_tail(S, K, data):
    Q = pd.DataFrame({v: K[v][0] for v in QUANT}, index=CODES)
    G = Q.loc[CODES[1:]] / Q.loc["en"]
    top5 = (G.rank(ascending=False) <= 5).sum(axis=1)
    for l in ["is", "zu", "he", "sw", "el"]:
        check(f"E.top5_count.{l}", int(top5[l]))
    non = CODES[1:]
    rho = Q.loc[non].corr(method="spearman")
    qv = [v for v in QUANT if v.startswith("qwen")]
    gv = [v for v in QUANT if v.startswith("gemma")]
    within = lambda vs: [rho.loc[a, b] for i, a in enumerate(vs) for b in vs[i + 1:]]
    check("E.spearman_within_qwen_median", float(np.median(within(qv))))
    check("E.spearman_within_gemma_median", float(np.median(within(gv))))
    check("E.spearman_across_median", float(np.median([rho.loc[a, b] for a in qv for b in gv])))
    # within prompt kind: Dolly 'instruct' prompts exist in every language (5 core / 15 added)
    kind = {}
    for line in (data / "chat_prompts.jsonl").open():
        r = json.loads(line)
        kind[r["id"]] = r["kind"]
    top3 = 0
    for v in QUANT:
        ref = S[REF_OF[v]]
        own = ref[ref.set == "own"].copy()
        own["kind"] = [kind[i.rsplit("#", 1)[0]] for i in own.index]
        own["d"] = own.slp - S[v].loc[own.index].slp
        own["H"] = -own.slp
        a = own[own.kind == "instruct"].groupby("lang")[["d", "n", "H"]].sum()
        kl, h = a.d / a.n, a.H / a.n
        rk = kl.rank(ascending=False)
        top3 += int(rk["zu"] <= 3 and rk["is"] <= 3)
        med = np.median(kl[CORE])
        check(f"E.instruct_zu_over_core.{v}", kl["zu"] / med)
        check(f"E.instruct_is_over_core.{v}", kl["is"] / med)
        per_h = np.median(kl[CORE] / h[CORE])
        check(f"E.instruct_per_entropy_is.{v}", (kl["is"] / h["is"]) / per_h)
        check(f"E.instruct_per_entropy_zu.{v}", (kl["zu"] / h["zu"]) / per_h)
        # core-language gap without translation prompts (English translates INTO English, the others out of it)
        b = own[own.kind != "translation"].groupby("lang")[["d", "n"]].sum()
        klb = b.d / b.n
        check(f"B.core_median_gap_no_translation.{v}", float(np.median(klb[CORE]) / klb["en"]))
        check(f"B.core_median_gap_all_kinds.{v}", float(np.median(Q[v][CORE]) / Q[v]["en"]))
    check("E.instruct_zu_and_is_top3_count", top3)
    # entropy: BF16's own NLL on its samples (Monte-Carlo entropy) per language vs per-language KL
    for v in QUANT:
        ref = S[REF_OF[v]]
        own = ref[ref.set == "own"]
        a = own.groupby("lang")[["slp", "n"]].sum()
        H = (-a.slp / a.n).loc[CODES]
        check(f"E.spearman_kl_entropy.{v}", spearman(Q[v], H))
        check(f"E.per_entropy_gap.{v}", float(np.median(Q[v][non] / H[non]) / (Q[v]["en"] / H["en"])))


def default_per_language(rep):
    """per-language metrics of run 1's table `rep` as tables.py computes them (analyze.py default: per-family random
    streams; accuracy CIs resample items)."""
    import analyze
    ref, variants = LEGACY_GROUPS[rep]
    return {v: json.loads(json.dumps(analyze.jsonable(analyze.analyze(_STATE["results"], ref, v, "none")[0])))
            for v in variants}


def sec_accuracy():
    rows = []
    for rep in ["qwen38", "qwen38_gguf", "gemma4", "gemma4_gguf"]:
        pl = default_per_language(rep)
        for v, langs in pl.items():
            for lang, r in langs.items():
                for b in BENCHES:
                    if f"d_{b}" in r:
                        d, lo, hi = r[f"d_{b}"]
                        rows.append(dict(v=v, lang=lang, bench=b, d=d, lo=lo, hi=hi, flip=r[f"flip_{b}"],
                                         kl=r.get("kl_own", [np.nan])[0]))
    A = pd.DataFrame(rows)
    ctl = A[A.v.str.endswith("gguf-bf16")]
    Q = A[A.v.isin(QUANT)]
    check("F.cells", len(Q))
    check("F.sig_drops", int((Q.hi < 0).sum())); check("F.sig_gains", int((Q.lo > 0).sum()))
    check("F.sig_drops_redhat_nvfp4", int((Q[Q.v == "gemma4-redhat-nvfp4"].hi < 0).sum()))
    check("F.control_cells", len(ctl))
    check("F.control_sig_drops", int((ctl.hi < 0).sum())); check("F.control_sig_gains", int((ctl.lo > 0).sum()))
    for b in BENCHES:
        g = Q[Q.bench == b]
        check(f"F.spearman_kl_dacc.{b}", spearman(g.kl, g.d))
        check(f"F.spearman_kl_flip.{b}", spearman(g.kl, g.flip))
        check(f"F.control_flip.{b}", float(ctl[ctl.bench == b].flip.mean()))
        check(f"F.quant_flip.{b}", float(g.flip.mean()))
    agg = Q.groupby("v").agg(kl=("kl", "median"), d=("d", "mean"))
    check("F.ckpt_spearman_kl_meandacc", spearman(agg.kl, agg.d))
    for v in QUANT:
        check(f"F.mean_dacc.{v}", float(agg.loc[v, "d"]))
        check(f"F.sig_drops.{v}", int((Q[Q.v == v].hi < 0).sum()))


def sec_validity(S, results, log):
    # Gemma reference documents: no BOS -> degenerate NLL; Qwen has no BOS by design
    for ref in REFS.values():
        r = pd.read_parquet(results / ref / "score.parquet")
        lp = np.concatenate(r[r.set == "ref"].logprobs.values)
        first = np.concatenate([np.asarray(x)[:1] for x in r[r.set == "ref"].logprobs])
        own = np.concatenate(r[r.set == "own"].logprobs.values)
        check(f"G.ref_nll.{ref}", -lp.mean()); check(f"G.ref_first_token_nll.{ref}", -first.mean())
        check(f"G.own_nll.{ref}", -own.mean())
    if log and log.exists():
        bos = re.findall(r'"base": "([^"]+)".*?"bos": (\[[^\]]*\])', log.read_text(errors="replace"))
        check("G.gemma_bos_tokens_in_prepare", len(json.loads(dict(bos)["google/gemma-4-26B-A4B-it"])), 0, 0)
    r = S["gemma4-bf16"]
    ref = r[r.set == "ref"]
    for v in ["gemma4-cyankiwi-awq", "gemma4-redhat-fp8", "gemma4-gguf-bf16"]:
        d = (ref.slp - S[v].loc[ref.index].slp) / ref.n
        check(f"G.ref_dnll_per_doc_median.{v}", float(np.median(d)))
        check(f"G.ref_docs_positive_share.{v}", float((d > 0).mean()))
    # engine control: llama.cpp BF16 vs vLLM BF16
    for b in REFS:
        v = f"{b}-gguf-bf16"
        ref = S[REFS[b]]
        own = ref[ref.set == "own"]
        d = own.slp - S[v].loc[own.index].slp
        a = pd.DataFrame({"lang": own.lang, "d": d, "n": own.n}).groupby("lang").sum()
        check(f"G.control_max_abs_lang_kl.{v}", float((a.d / a.n).abs().max()))
        check(f"G.control_pooled_kl.{v}", float(d.sum() / own.n.sum()))
        rt = pd.read_parquet(results / REFS[b] / "score.parquet").set_index("id")
        ct = pd.read_parquet(results / v / "score.parquet").set_index("id")
        rt = rt[rt.set == "own"]
        ct = ct.loc[rt.index]
        t1r = np.concatenate(rt.top1.values); t1c = np.concatenate(ct.top1.values)
        dl = np.concatenate(rt.logprobs.values) - np.concatenate(ct.logprobs.values)
        check(f"G.control_token_rms.{v}", float(np.sqrt((dl ** 2).mean())))
        check(f"G.control_top1_disagree_pct.{v}", float(100 * (t1r != t1c).mean()))
    # negative per-language KL among quantized checkpoints; cells whose CI includes 0
    neg = ci0 = 0
    for rep in ["qwen38", "qwen38_gguf", "gemma4", "gemma4_gguf"]:
        pl = legacy_summary(rep)["per_language"]
        for v, langs in pl.items():
            if v in QUANT:
                for row in langs.values():
                    neg += row["kl_own"][0] < 0
                    ci0 += row["kl_own"][1] <= 0
    check("G.quant_negative_kl_cells", int(neg)); check("G.quant_kl_ci_includes_zero_cells", int(ci0))
    # sample sizes
    own = S["qwen38-bf16"][S["qwen38-bf16"].set == "own"]
    check("G.own_samples_per_lang_min", int(own.groupby("lang").size().min()))
    check("G.own_tokens_per_lang_min", int(own.groupby("lang").n.sum().min()))
    # fidelity: LID confusions with sibling languages
    lab = []
    for d in sorted(results.iterdir()):
        f = d / "fidelity_lid.parquet"
        if f.exists():
            x = pd.read_parquet(f)
            x = x[(x.kind != "translation") & x.lid_det & ~x.lid_ok]
            lab.append(x)
    L = pd.concat(lab)
    check("G.fid_hi_as_anp", int(((L.lang == "hi") & (L.lid == "anp_Deva")).sum()))
    check("G.fid_de_as_gsw", int(((L.lang == "de") & (L.lid == "gsw_Latn")).sum()))
    sib = {"hi": {"anp_Deva"}, "de": {"gsw_Latn"}, "da": {"nob_Latn"}, "zu": {"ssw_Latn", "xho_Latn", "nde_Latn"},
           "sw": {"swc_Latn"}}
    fid = {}
    for d in sorted(results.iterdir()):
        f = d / "fidelity_lid.parquet"
        if f.exists():
            x = pd.read_parquet(f)
            x = x[(x.kind != "translation") & x.lid_det]
            ok = x.lid_ok.values | np.array([lab_ in sib.get(l, ()) for lab_, l in zip(x.lid, x.lang)])
            fid[d.name] = pd.Series(ok, index=x.lang.values).groupby(level=0).mean() * 100
    check("G.fid_hi_corrected.qwen38-bf16", float(fid["qwen38-bf16"]["hi"]))
    check("G.fid_hi_corrected.gemma4-bf16", float(fid["gemma4-bf16"]["hi"]))
    worst = max(float((fid[v] - fid[REF_OF[v]]).abs().max()) for v in QUANT)
    check("G.fid_corrected_max_abs_diff_vs_ref_pts", worst)
    # runtime configuration read from the log
    if log and log.exists():
        txt = log.read_text(errors="replace")
        runs = re.split(r"=== \[[^\]]*\] run ", txt)[1:]
        fp8kv = sorted(r.split()[0] for r in runs
                       if "kv_cache_dtype=fp8" in r or "kv_cache_dtype=torch.float8" in r)
        check("G.fp8_kv_cache_runs", ",".join(fp8kv),
              "gemma4-nvidia-nvfp4,qwen38-radixark-nvfp4,qwen38-unsloth-nvfp4", None)
        unscaled = sorted(r.split()[0] for r in runs if "Using KV cache scaling factor 1.0" in r)
        check("G.fp8_kv_scale_1.0_runs", ",".join(unscaled), "gemma4-nvidia-nvfp4,qwen38-radixark-nvfp4", None)
        warn = sorted(r.split()[0] for r in runs if "global scale is different" in r or "must match w3_weight_scale"
                      in r)
        check("G.fused_scale_mismatch_warning_runs", ",".join(warn), "gemma4-nvidia-nvfp4,gemma4-redhat-nvfp4", None)
        w4a4 = sorted(r.split()[0] for r in runs if "NvFp4LinearKernel" in r or "NvFp4 MoE backend" in r)
        check("G.nvfp4_cutlass_w4a4_runs", ",".join(w4a4),
              "gemma4-nvidia-nvfp4,gemma4-redhat-nvfp4,qwen38-nvidia-nvfp4,qwen38-radixark-nvfp4,qwen38-unsloth-nvfp4",
              None)
    # no variant reuses another's outputs: per-sequence logprob sums differ for every pair
    names = sorted(S)
    same = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
            if np.allclose(S[a].slp.values, S[b].loc[S[a].index].slp.values)]
    check("G.identical_score_pairs", len(same), 0, 0)


# ------------------------------------------------------------------------------------------------------- expectations
# Values of the published run 1 (seeded bootstrap restarted per base model as in tables.py; accuracy CIs as
# tables.py computes them; tolerance = 0.001 + 0.2% of the value).
EXPECT = {
    "B.kl_en_x1000.qwen38-fp8": (3.7525, 0.0085),
    "B.kl_nonen_x1000.qwen38-fp8": (4.0364, 0.0091),
    "B.geo_gap.qwen38-fp8": (1.0147, 0.0030),
    "B.geo_gap_lo.qwen38-fp8": (0.7563, 0.0025),
    "B.geo_gap_hi.qwen38-fp8": (1.3722, 0.0037),
    "B.kl_en_x1000.qwen38-unsloth-nvfp4": (17.9237, 0.0368),
    "B.kl_nonen_x1000.qwen38-unsloth-nvfp4": (26.1616, 0.0533),
    "B.geo_gap.qwen38-unsloth-nvfp4": (1.4220, 0.0038),
    "B.geo_gap_lo.qwen38-unsloth-nvfp4": (1.1807, 0.0034),
    "B.geo_gap_hi.qwen38-unsloth-nvfp4": (1.7802, 0.0046),
    "B.kl_en_x1000.qwen38-cyankiwi-awq": (13.7937, 0.0286),
    "B.kl_nonen_x1000.qwen38-cyankiwi-awq": (21.0145, 0.0430),
    "B.geo_gap.qwen38-cyankiwi-awq": (1.4410, 0.0039),
    "B.geo_gap_lo.qwen38-cyankiwi-awq": (1.1726, 0.0033),
    "B.geo_gap_hi.qwen38-cyankiwi-awq": (1.8523, 0.0047),
    "B.kl_en_x1000.qwen38-radixark-nvfp4": (31.1451, 0.0633),
    "B.kl_nonen_x1000.qwen38-radixark-nvfp4": (49.6847, 0.1004),
    "B.geo_gap.qwen38-radixark-nvfp4": (1.5211, 0.0040),
    "B.geo_gap_lo.qwen38-radixark-nvfp4": (1.3573, 0.0037),
    "B.geo_gap_hi.qwen38-radixark-nvfp4": (1.7100, 0.0044),
    "B.kl_en_x1000.qwen38-nvidia-nvfp4": (25.9036, 0.0528),
    "B.kl_nonen_x1000.qwen38-nvidia-nvfp4": (42.0241, 0.0850),
    "B.geo_gap.qwen38-nvidia-nvfp4": (1.5468, 0.0041),
    "B.geo_gap_lo.qwen38-nvidia-nvfp4": (1.2602, 0.0035),
    "B.geo_gap_hi.qwen38-nvidia-nvfp4": (1.9494, 0.0049),
    "B.kl_en_x1000.qwen38-unsloth-udq4km": (5.9898, 0.0130),
    "B.kl_nonen_x1000.qwen38-unsloth-udq4km": (8.2345, 0.0175),
    "B.geo_gap.qwen38-unsloth-udq4km": (1.2940, 0.0036),
    "B.geo_gap_lo.qwen38-unsloth-udq4km": (0.9084, 0.0028),
    "B.geo_gap_hi.qwen38-unsloth-udq4km": (1.9513, 0.0049),
    "B.kl_en_x1000.qwen38-unsloth-udq4kxl": (3.5908, 0.0082),
    "B.kl_nonen_x1000.qwen38-unsloth-udq4kxl": (5.7384, 0.0125),
    "B.geo_gap.qwen38-unsloth-udq4kxl": (1.4938, 0.0040),
    "B.geo_gap_lo.qwen38-unsloth-udq4kxl": (0.9983, 0.0030),
    "B.geo_gap_hi.qwen38-unsloth-udq4kxl": (2.6630, 0.0063),
    "B.kl_en_x1000.gemma4-nvidia-nvfp4": (53.7723, 0.1085),
    "B.kl_nonen_x1000.gemma4-nvidia-nvfp4": (79.1316, 0.1593),
    "B.geo_gap.gemma4-nvidia-nvfp4": (1.3484, 0.0037),
    "B.geo_gap_lo.gemma4-nvidia-nvfp4": (1.1003, 0.0032),
    "B.geo_gap_hi.gemma4-nvidia-nvfp4": (1.6728, 0.0043),
    "B.kl_en_x1000.gemma4-cyankiwi-awq": (59.1436, 0.1193),
    "B.kl_nonen_x1000.gemma4-cyankiwi-awq": (82.7056, 0.1664),
    "B.geo_gap.gemma4-cyankiwi-awq": (1.3348, 0.0037),
    "B.geo_gap_lo.gemma4-cyankiwi-awq": (1.0416, 0.0031),
    "B.geo_gap_hi.gemma4-cyankiwi-awq": (1.7411, 0.0045),
    "B.kl_en_x1000.gemma4-redhat-nvfp4": (175.2788, 0.3516),
    "B.kl_nonen_x1000.gemma4-redhat-nvfp4": (221.1733, 0.4433),
    "B.geo_gap.gemma4-redhat-nvfp4": (1.2083, 0.0034),
    "B.geo_gap_lo.gemma4-redhat-nvfp4": (1.0165, 0.0030),
    "B.geo_gap_hi.gemma4-redhat-nvfp4": (1.4613, 0.0039),
    "B.kl_en_x1000.gemma4-redhat-fp8": (13.5344, 0.0281),
    "B.kl_nonen_x1000.gemma4-redhat-fp8": (20.0620, 0.0411),
    "B.geo_gap.gemma4-redhat-fp8": (1.3982, 0.0038),
    "B.geo_gap_lo.gemma4-redhat-fp8": (1.0598, 0.0031),
    "B.geo_gap_hi.gemma4-redhat-fp8": (1.9205, 0.0048),
    "B.kl_en_x1000.gemma4-unsloth-udq4km": (10.3226, 0.0216),
    "B.kl_nonen_x1000.gemma4-unsloth-udq4km": (19.6905, 0.0404),
    "B.geo_gap.gemma4-unsloth-udq4km": (1.7596, 0.0045),
    "B.geo_gap_lo.gemma4-unsloth-udq4km": (1.2995, 0.0036),
    "B.geo_gap_hi.gemma4-unsloth-udq4km": (2.5316, 0.0061),
    "B.kl_en_x1000.gemma4-unsloth-udq4kxl": (10.5026, 0.0220),
    "B.kl_nonen_x1000.gemma4-unsloth-udq4kxl": (19.3101, 0.0396),
    "B.geo_gap.gemma4-unsloth-udq4kxl": (1.6907, 0.0044),
    "B.geo_gap_lo.gemma4-unsloth-udq4kxl": (1.2332, 0.0035),
    "B.geo_gap_hi.gemma4-unsloth-udq4kxl": (2.4519, 0.0059),
    "C.gemma_redhat_vs_nvidia.did": (0.8961, 0.0028),
    "C.gemma_redhat_vs_nvidia.did_lo": (0.8024, 0.0026),
    "C.gemma_redhat_vs_nvidia.did_hi": (1.0145, 0.0030),
    "C.gemma_redhat_vs_nvidia.ratio_en": (3.2597, 0.0075),
    "C.gemma_redhat_vs_nvidia.ratio_en_lo": (2.9042, 0.0068),
    "C.gemma_redhat_vs_nvidia.ratio_en_hi": (3.6613, 0.0083),
    "C.gemma_redhat_vs_nvidia.ratio_nonen": (2.7950, 0.0066),
    "C.gemma_redhat_vs_nvidia.ratio_nonen_lo": (2.7316, 0.0065),
    "C.gemma_redhat_vs_nvidia.ratio_nonen_hi": (2.8652, 0.0067),
    "C.qwen_radixark_vs_nvidia.did": (0.9834, 0.0030),
    "C.qwen_radixark_vs_nvidia.did_lo": (0.8154, 0.0026),
    "C.qwen_radixark_vs_nvidia.did_hi": (1.1678, 0.0033),
    "C.qwen_radixark_vs_nvidia.ratio_en": (1.2023, 0.0034),
    "C.qwen_radixark_vs_nvidia.ratio_en_lo": (1.0152, 0.0030),
    "C.qwen_radixark_vs_nvidia.ratio_en_hi": (1.4500, 0.0039),
    "C.qwen_radixark_vs_nvidia.ratio_nonen": (1.1823, 0.0034),
    "C.qwen_radixark_vs_nvidia.ratio_nonen_lo": (1.1539, 0.0033),
    "C.qwen_radixark_vs_nvidia.ratio_nonen_hi": (1.2115, 0.0034),
    "C.qwen_unsloth_vs_nvidia.did": (0.9193, 0.0028),
    "C.qwen_unsloth_vs_nvidia.did_lo": (0.7726, 0.0025),
    "C.qwen_unsloth_vs_nvidia.did_hi": (1.0948, 0.0032),
    "C.qwen_unsloth_vs_nvidia.ratio_en": (0.6919, 0.0024),
    "C.qwen_unsloth_vs_nvidia.ratio_en_lo": (0.5797, 0.0022),
    "C.qwen_unsloth_vs_nvidia.ratio_en_hi": (0.8216, 0.0026),
    "C.qwen_unsloth_vs_nvidia.ratio_nonen": (0.6225, 0.0022),
    "C.qwen_unsloth_vs_nvidia.ratio_nonen_lo": (0.6028, 0.0022),
    "C.qwen_unsloth_vs_nvidia.ratio_nonen_hi": (0.6426, 0.0023),
    "C.qwen_fp8_vs_nvidia.did": (0.6560, 0.0023),
    "C.qwen_fp8_vs_nvidia.did_lo": (0.4710, 0.0019),
    "C.qwen_fp8_vs_nvidia.did_hi": (0.8757, 0.0028),
    "C.qwen_fp8_vs_nvidia.ratio_en": (0.1449, 0.0013),
    "C.qwen_fp8_vs_nvidia.ratio_en_lo": (0.1079, 0.0012),
    "C.qwen_fp8_vs_nvidia.ratio_en_hi": (0.1897, 0.0014),
    "C.qwen_fp8_vs_nvidia.ratio_nonen": (0.0960, 0.0012),
    "C.qwen_fp8_vs_nvidia.ratio_nonen_lo": (0.0887, 0.0012),
    "C.qwen_fp8_vs_nvidia.ratio_nonen_hi": (0.1039, 0.0012),
    "C.gemma_fp8_vs_nvidia.did": (1.0369, 0.0031),
    "C.gemma_fp8_vs_nvidia.did_lo": (0.8790, 0.0028),
    "C.gemma_fp8_vs_nvidia.did_hi": (1.2678, 0.0035),
    "C.gemma_fp8_vs_nvidia.ratio_en": (0.2517, 0.0015),
    "C.gemma_fp8_vs_nvidia.ratio_en_lo": (0.2062, 0.0014),
    "C.gemma_fp8_vs_nvidia.ratio_en_hi": (0.2932, 0.0016),
    "C.gemma_fp8_vs_nvidia.ratio_nonen": (0.2535, 0.0015),
    "C.gemma_fp8_vs_nvidia.ratio_nonen_lo": (0.2423, 0.0015),
    "C.gemma_fp8_vs_nvidia.ratio_nonen_hi": (0.2658, 0.0015),
    "C.gemma_udq4km_vs_nvidia.did": (1.3049, 0.0036),
    "C.gemma_udq4km_vs_nvidia.did_lo": (1.0104, 0.0030),
    "C.gemma_udq4km_vs_nvidia.did_hi": (1.7613, 0.0045),
    "C.gemma_udq4km_vs_nvidia.ratio_en": (0.1920, 0.0014),
    "C.gemma_udq4km_vs_nvidia.ratio_en_lo": (0.1432, 0.0013),
    "C.gemma_udq4km_vs_nvidia.ratio_en_hi": (0.2481, 0.0015),
    "C.gemma_udq4km_vs_nvidia.ratio_nonen": (0.2488, 0.0015),
    "C.gemma_udq4km_vs_nvidia.ratio_nonen_lo": (0.2384, 0.0015),
    "C.gemma_udq4km_vs_nvidia.ratio_nonen_hi": (0.2592, 0.0015),
    "C.qwen_calib_langs_did": (0.9637, 0.0029),
    "C.qwen_calib_langs_did_lo": (0.9063, 0.0028),
    "C.qwen_calib_langs_did_hi": (1.0292, 0.0031),
    "D.bpw.qwen38-fp8": (8.6623, 0.0183),
    "D.bpw.qwen38-unsloth-nvfp4": (6.3984, 0.0138),
    "D.bpw.qwen38-cyankiwi-awq": (5.7224, 0.0124),
    "D.bpw.qwen38-radixark-nvfp4": (5.9614, 0.0129),
    "D.bpw.qwen38-nvidia-nvfp4": (5.9614, 0.0129),
    "D.bpw.qwen38-unsloth-udq4km": (4.8500, 0.0107),
    "D.bpw.qwen38-unsloth-udq4kxl": (5.1700, 0.0113),
    "D.bpw.gemma4-nvidia-nvfp4": (5.8049, 0.0126),
    "D.bpw.gemma4-cyankiwi-awq": (5.2976, 0.0116),
    "D.bpw.gemma4-redhat-nvfp4": (5.0389, 0.0111),
    "D.bpw.gemma4-redhat-fp8": (8.4163, 0.0178),
    "D.bpw.gemma4-unsloth-udq4km": (5.3700, 0.0117),
    "D.bpw.gemma4-unsloth-udq4kxl": (5.3900, 0.0118),
    "D.kl_ratio.qwen38-nvidia-nvfp4_over_qwen38-unsloth-udq4kxl": (7.3232, 0.0156),
    "D.kl_ratio_lo.qwen38-nvidia-nvfp4_over_qwen38-unsloth-udq4kxl": (6.8240, 0.0146),
    "D.kl_ratio_hi.qwen38-nvidia-nvfp4_over_qwen38-unsloth-udq4kxl": (7.8861, 0.0168),
    "D.kl_ratio.qwen38-cyankiwi-awq_over_qwen38-unsloth-udq4kxl": (3.6621, 0.0083),
    "D.kl_ratio_lo.qwen38-cyankiwi-awq_over_qwen38-unsloth-udq4kxl": (3.3849, 0.0078),
    "D.kl_ratio_hi.qwen38-cyankiwi-awq_over_qwen38-unsloth-udq4kxl": (3.9337, 0.0089),
    "D.kl_ratio.qwen38-unsloth-nvfp4_over_qwen38-unsloth-udq4kxl": (4.5590, 0.0101),
    "D.kl_ratio_lo.qwen38-unsloth-nvfp4_over_qwen38-unsloth-udq4kxl": (4.2526, 0.0095),
    "D.kl_ratio_hi.qwen38-unsloth-nvfp4_over_qwen38-unsloth-udq4kxl": (4.8920, 0.0108),
    "D.kl_ratio.qwen38-fp8_over_qwen38-unsloth-udq4kxl": (0.7034, 0.0024),
    "D.kl_ratio_lo.qwen38-fp8_over_qwen38-unsloth-udq4kxl": (0.6334, 0.0023),
    "D.kl_ratio_hi.qwen38-fp8_over_qwen38-unsloth-udq4kxl": (0.7780, 0.0026),
    "D.kl_ratio.gemma4-nvidia-nvfp4_over_gemma4-unsloth-udq4kxl": (4.0979, 0.0092),
    "D.kl_ratio_lo.gemma4-nvidia-nvfp4_over_gemma4-unsloth-udq4kxl": (3.9282, 0.0089),
    "D.kl_ratio_hi.gemma4-nvidia-nvfp4_over_gemma4-unsloth-udq4kxl": (4.2808, 0.0096),
    "D.kl_ratio.gemma4-cyankiwi-awq_over_gemma4-unsloth-udq4kxl": (4.2830, 0.0096),
    "D.kl_ratio_lo.gemma4-cyankiwi-awq_over_gemma4-unsloth-udq4kxl": (4.1031, 0.0092),
    "D.kl_ratio_hi.gemma4-cyankiwi-awq_over_gemma4-unsloth-udq4kxl": (4.4740, 0.0099),
    "D.kl_ratio.gemma4-redhat-nvfp4_over_gemma4-unsloth-udq4kxl": (11.4537, 0.0239),
    "D.kl_ratio_lo.gemma4-redhat-nvfp4_over_gemma4-unsloth-udq4kxl": (10.9922, 0.0230),
    "D.kl_ratio_hi.gemma4-redhat-nvfp4_over_gemma4-unsloth-udq4kxl": (11.9564, 0.0249),
    "D.kl_ratio.gemma4-redhat-fp8_over_gemma4-unsloth-udq4kxl": (1.0389, 0.0031),
    "D.kl_ratio_lo.gemma4-redhat-fp8_over_gemma4-unsloth-udq4kxl": (0.9863, 0.0030),
    "D.kl_ratio_hi.gemma4-redhat-fp8_over_gemma4-unsloth-udq4kxl": (1.0949, 0.0032),
    "E.top5_count.is": (13, 0),
    "E.top5_count.zu": (13, 0),
    "E.top5_count.he": (12, 0),
    "E.top5_count.sw": (9, 0),
    "E.top5_count.el": (6, 0),
    "E.spearman_within_qwen_median": (0.8005, 0.0026),
    "E.spearman_within_gemma_median": (0.7690, 0.0025),
    "E.spearman_across_median": (0.4330, 0.0019),
    "E.instruct_zu_over_core.qwen38-fp8": (1.8495, 0.0047),
    "E.instruct_is_over_core.qwen38-fp8": (2.3466, 0.0057),
    "E.instruct_per_entropy_is.qwen38-fp8": (1.1171, 0.0032),
    "E.instruct_per_entropy_zu.qwen38-fp8": (0.9145, 0.0028),
    "B.core_median_gap_no_translation.qwen38-fp8": (0.9778, 0.0030),
    "B.core_median_gap_all_kinds.qwen38-fp8": (0.9947, 0.0030),
    "E.instruct_zu_over_core.qwen38-unsloth-nvfp4": (1.4502, 0.0039),
    "E.instruct_is_over_core.qwen38-unsloth-nvfp4": (1.7147, 0.0044),
    "E.instruct_per_entropy_is.qwen38-unsloth-nvfp4": (0.9543, 0.0029),
    "E.instruct_per_entropy_zu.qwen38-unsloth-nvfp4": (0.8383, 0.0027),
    "B.core_median_gap_no_translation.qwen38-unsloth-nvfp4": (1.2802, 0.0036),
    "B.core_median_gap_all_kinds.qwen38-unsloth-nvfp4": (1.3236, 0.0036),
    "E.instruct_zu_over_core.qwen38-cyankiwi-awq": (2.0803, 0.0052),
    "E.instruct_is_over_core.qwen38-cyankiwi-awq": (1.8345, 0.0047),
    "E.instruct_per_entropy_is.qwen38-cyankiwi-awq": (0.9312, 0.0029),
    "E.instruct_per_entropy_zu.qwen38-cyankiwi-awq": (1.0968, 0.0032),
    "B.core_median_gap_no_translation.qwen38-cyankiwi-awq": (1.2703, 0.0035),
    "B.core_median_gap_all_kinds.qwen38-cyankiwi-awq": (1.2473, 0.0035),
    "E.instruct_zu_over_core.qwen38-radixark-nvfp4": (2.1225, 0.0052),
    "E.instruct_is_over_core.qwen38-radixark-nvfp4": (1.8802, 0.0048),
    "E.instruct_per_entropy_is.qwen38-radixark-nvfp4": (0.9707, 0.0029),
    "E.instruct_per_entropy_zu.qwen38-radixark-nvfp4": (1.1382, 0.0033),
    "B.core_median_gap_no_translation.qwen38-radixark-nvfp4": (1.2704, 0.0035),
    "B.core_median_gap_all_kinds.qwen38-radixark-nvfp4": (1.2995, 0.0036),
    "E.instruct_zu_over_core.qwen38-nvidia-nvfp4": (1.9380, 0.0049),
    "E.instruct_is_over_core.qwen38-nvidia-nvfp4": (1.9385, 0.0049),
    "E.instruct_per_entropy_is.qwen38-nvidia-nvfp4": (0.9704, 0.0029),
    "E.instruct_per_entropy_zu.qwen38-nvidia-nvfp4": (1.0077, 0.0030),
    "B.core_median_gap_no_translation.qwen38-nvidia-nvfp4": (1.3013, 0.0036),
    "B.core_median_gap_all_kinds.qwen38-nvidia-nvfp4": (1.3238, 0.0036),
    "E.instruct_zu_over_core.qwen38-unsloth-udq4km": (1.8273, 0.0047),
    "E.instruct_is_over_core.qwen38-unsloth-udq4km": (2.4553, 0.0059),
    "E.instruct_per_entropy_is.qwen38-unsloth-udq4km": (1.1550, 0.0033),
    "E.instruct_per_entropy_zu.qwen38-unsloth-udq4km": (0.8932, 0.0028),
    "B.core_median_gap_no_translation.qwen38-unsloth-udq4km": (1.0856, 0.0032),
    "B.core_median_gap_all_kinds.qwen38-unsloth-udq4km": (1.1074, 0.0032),
    "E.instruct_zu_over_core.qwen38-unsloth-udq4kxl": (1.8019, 0.0046),
    "E.instruct_is_over_core.qwen38-unsloth-udq4kxl": (2.1092, 0.0052),
    "E.instruct_per_entropy_is.qwen38-unsloth-udq4kxl": (1.1075, 0.0032),
    "E.instruct_per_entropy_zu.qwen38-unsloth-udq4kxl": (0.9832, 0.0030),
    "B.core_median_gap_no_translation.qwen38-unsloth-udq4kxl": (1.2798, 0.0036),
    "B.core_median_gap_all_kinds.qwen38-unsloth-udq4kxl": (1.3166, 0.0036),
    "E.instruct_zu_over_core.gemma4-nvidia-nvfp4": (2.6734, 0.0063),
    "E.instruct_is_over_core.gemma4-nvidia-nvfp4": (2.9858, 0.0070),
    "E.instruct_per_entropy_is.gemma4-nvidia-nvfp4": (2.1818, 0.0054),
    "E.instruct_per_entropy_zu.gemma4-nvidia-nvfp4": (1.5592, 0.0041),
    "B.core_median_gap_no_translation.gemma4-nvidia-nvfp4": (1.0875, 0.0032),
    "B.core_median_gap_all_kinds.gemma4-nvidia-nvfp4": (1.1240, 0.0032),
    "E.instruct_zu_over_core.gemma4-cyankiwi-awq": (1.9391, 0.0049),
    "E.instruct_is_over_core.gemma4-cyankiwi-awq": (2.2554, 0.0055),
    "E.instruct_per_entropy_is.gemma4-cyankiwi-awq": (1.7428, 0.0045),
    "E.instruct_per_entropy_zu.gemma4-cyankiwi-awq": (1.1959, 0.0034),
    "B.core_median_gap_no_translation.gemma4-cyankiwi-awq": (1.1960, 0.0034),
    "B.core_median_gap_all_kinds.gemma4-cyankiwi-awq": (1.2038, 0.0034),
    "E.instruct_zu_over_core.gemma4-redhat-nvfp4": (2.0273, 0.0051),
    "E.instruct_is_over_core.gemma4-redhat-nvfp4": (2.3702, 0.0057),
    "E.instruct_per_entropy_is.gemma4-redhat-nvfp4": (1.6595, 0.0043),
    "E.instruct_per_entropy_zu.gemma4-redhat-nvfp4": (1.1328, 0.0033),
    "B.core_median_gap_no_translation.gemma4-redhat-nvfp4": (1.0642, 0.0031),
    "B.core_median_gap_all_kinds.gemma4-redhat-nvfp4": (1.0672, 0.0031),
    "E.instruct_zu_over_core.gemma4-redhat-fp8": (2.1279, 0.0053),
    "E.instruct_is_over_core.gemma4-redhat-fp8": (2.8484, 0.0067),
    "E.instruct_per_entropy_is.gemma4-redhat-fp8": (2.0910, 0.0052),
    "E.instruct_per_entropy_zu.gemma4-redhat-fp8": (1.2467, 0.0035),
    "B.core_median_gap_no_translation.gemma4-redhat-fp8": (1.1817, 0.0034),
    "B.core_median_gap_all_kinds.gemma4-redhat-fp8": (1.2193, 0.0034),
    "E.instruct_zu_over_core.gemma4-unsloth-udq4km": (1.9747, 0.0049),
    "E.instruct_is_over_core.gemma4-unsloth-udq4km": (2.7077, 0.0064),
    "E.instruct_per_entropy_is.gemma4-unsloth-udq4km": (1.9891, 0.0050),
    "E.instruct_per_entropy_zu.gemma4-unsloth-udq4km": (1.1622, 0.0033),
    "B.core_median_gap_no_translation.gemma4-unsloth-udq4km": (1.4157, 0.0038),
    "B.core_median_gap_all_kinds.gemma4-unsloth-udq4km": (1.4854, 0.0040),
    "E.instruct_zu_over_core.gemma4-unsloth-udq4kxl": (1.9932, 0.0050),
    "E.instruct_is_over_core.gemma4-unsloth-udq4kxl": (2.7159, 0.0064),
    "E.instruct_per_entropy_is.gemma4-unsloth-udq4kxl": (1.9926, 0.0050),
    "E.instruct_per_entropy_zu.gemma4-unsloth-udq4kxl": (1.1715, 0.0033),
    "B.core_median_gap_no_translation.gemma4-unsloth-udq4kxl": (1.3996, 0.0038),
    "B.core_median_gap_all_kinds.gemma4-unsloth-udq4kxl": (1.4238, 0.0038),
    "E.instruct_zu_and_is_top3_count": (12, 0),
    "E.spearman_kl_entropy.qwen38-fp8": (0.7370, 0.0025),
    "E.per_entropy_gap.qwen38-fp8": (0.5728, 0.0021),
    "E.spearman_kl_entropy.qwen38-unsloth-nvfp4": (0.7935, 0.0026),
    "E.per_entropy_gap.qwen38-unsloth-nvfp4": (0.8524, 0.0027),
    "E.spearman_kl_entropy.qwen38-cyankiwi-awq": (0.8794, 0.0028),
    "E.per_entropy_gap.qwen38-cyankiwi-awq": (0.8689, 0.0027),
    "E.spearman_kl_entropy.qwen38-radixark-nvfp4": (0.9186, 0.0028),
    "E.per_entropy_gap.qwen38-radixark-nvfp4": (0.9297, 0.0029),
    "E.spearman_kl_entropy.qwen38-nvidia-nvfp4": (0.9341, 0.0029),
    "E.per_entropy_gap.qwen38-nvidia-nvfp4": (0.9219, 0.0028),
    "E.spearman_kl_entropy.qwen38-unsloth-udq4km": (0.8038, 0.0026),
    "E.per_entropy_gap.qwen38-unsloth-udq4km": (0.7944, 0.0026),
    "E.spearman_kl_entropy.qwen38-unsloth-udq4kxl": (0.8474, 0.0027),
    "E.per_entropy_gap.qwen38-unsloth-udq4kxl": (0.8510, 0.0027),
    "E.spearman_kl_entropy.gemma4-nvidia-nvfp4": (0.2414, 0.0015),
    "E.per_entropy_gap.gemma4-nvidia-nvfp4": (1.2102, 0.0034),
    "E.spearman_kl_entropy.gemma4-cyankiwi-awq": (0.2013, 0.0014),
    "E.per_entropy_gap.gemma4-cyankiwi-awq": (1.3063, 0.0036),
    "E.spearman_kl_entropy.gemma4-redhat-nvfp4": (0.3442, 0.0017),
    "E.per_entropy_gap.gemma4-redhat-nvfp4": (1.1278, 0.0033),
    "E.spearman_kl_entropy.gemma4-redhat-fp8": (0.2107, 0.0014),
    "E.per_entropy_gap.gemma4-redhat-fp8": (1.3049, 0.0036),
    "E.spearman_kl_entropy.gemma4-unsloth-udq4km": (-0.0158, 0.0010),
    "E.per_entropy_gap.gemma4-unsloth-udq4km": (1.5921, 0.0042),
    "E.spearman_kl_entropy.gemma4-unsloth-udq4kxl": (-0.0398, 0.0011),
    "E.per_entropy_gap.gemma4-unsloth-udq4kxl": (1.5410, 0.0041),
    "F.cells": (1001, 0),
    "F.sig_drops": (55, 0),
    "F.sig_gains": (10, 0),
    "F.sig_drops_redhat_nvfp4": (18, 0),
    "F.control_cells": (154, 0),
    "F.control_sig_drops": (3, 0),
    "F.control_sig_gains": (1, 0),
    "F.spearman_kl_dacc.belebele": (-0.3413, 0.0017),
    "F.spearman_kl_flip.belebele": (0.5590, 0.0021),
    "F.control_flip.belebele": (0.6111, 0.0022),
    "F.quant_flip.belebele": (2.4308, 0.0059),
    "F.spearman_kl_dacc.gmmlu_lite": (-0.3727, 0.0017),
    "F.spearman_kl_flip.gmmlu_lite": (0.8224, 0.0026),
    "F.control_flip.gmmlu_lite": (1.6827, 0.0044),
    "F.quant_flip.gmmlu_lite": (6.3876, 0.0138),
    "F.spearman_kl_dacc.include": (-0.2824, 0.0016),
    "F.spearman_kl_flip.include": (0.6671, 0.0023),
    "F.control_flip.include": (1.8764, 0.0048),
    "F.quant_flip.include": (7.7114, 0.0164),
    "F.spearman_kl_dacc.mgsm": (-0.1218, 0.0012),
    "F.spearman_kl_flip.mgsm": (-0.0740, 0.0011),
    "F.control_flip.mgsm": (5.8364, 0.0127),
    "F.quant_flip.mgsm": (8.3720, 0.0177),
    "F.ckpt_spearman_kl_meandacc": (-0.8736, 0.0027),
    "F.mean_dacc.qwen38-fp8": (-0.1080, 0.0012),
    "F.sig_drops.qwen38-fp8": (2, 0),
    "F.mean_dacc.qwen38-unsloth-nvfp4": (-0.7100, 0.0024),
    "F.sig_drops.qwen38-unsloth-nvfp4": (7, 0),
    "F.mean_dacc.qwen38-cyankiwi-awq": (-0.4211, 0.0018),
    "F.sig_drops.qwen38-cyankiwi-awq": (3, 0),
    "F.mean_dacc.qwen38-radixark-nvfp4": (-0.7910, 0.0026),
    "F.sig_drops.qwen38-radixark-nvfp4": (6, 0),
    "F.mean_dacc.qwen38-nvidia-nvfp4": (-0.5960, 0.0022),
    "F.sig_drops.qwen38-nvidia-nvfp4": (3, 0),
    "F.mean_dacc.qwen38-unsloth-udq4km": (-0.0589, 0.0011),
    "F.sig_drops.qwen38-unsloth-udq4km": (2, 0),
    "F.mean_dacc.qwen38-unsloth-udq4kxl": (0.0374, 0.0011),
    "F.sig_drops.qwen38-unsloth-udq4kxl": (0, 0),
    "F.mean_dacc.gemma4-nvidia-nvfp4": (-0.5591, 0.0021),
    "F.sig_drops.gemma4-nvidia-nvfp4": (6, 0),
    "F.mean_dacc.gemma4-cyankiwi-awq": (-0.4552, 0.0019),
    "F.sig_drops.gemma4-cyankiwi-awq": (4, 0),
    "F.mean_dacc.gemma4-redhat-nvfp4": (-1.9219, 0.0048),
    "F.sig_drops.gemma4-redhat-nvfp4": (18, 0),
    "F.mean_dacc.gemma4-redhat-fp8": (-0.2390, 0.0015),
    "F.sig_drops.gemma4-redhat-fp8": (2, 0),
    "F.mean_dacc.gemma4-unsloth-udq4km": (-0.1448, 0.0013),
    "F.sig_drops.gemma4-unsloth-udq4km": (1, 0),
    "F.mean_dacc.gemma4-unsloth-udq4kxl": (-0.0628, 0.0011),
    "F.sig_drops.gemma4-unsloth-udq4kxl": (1, 0),
    "G.ref_nll.qwen38-bf16": (2.3093, 0.0056),
    "G.ref_first_token_nll.qwen38-bf16": (5.3683, 0.0117),
    "G.own_nll.qwen38-bf16": (0.8077, 0.0026),
    "G.ref_nll.gemma4-bf16": (6.9059, 0.0148),
    "G.ref_first_token_nll.gemma4-bf16": (15.8997, 0.0328),
    "G.own_nll.gemma4-bf16": (0.2124, 0.0014),
    "G.gemma_bos_tokens_in_prepare": (0, 0),
    "G.ref_dnll_per_doc_median.gemma4-cyankiwi-awq": (0.6207, 0.0022),
    "G.ref_docs_positive_share.gemma4-cyankiwi-awq": (0.7939, 0.0026),
    "G.ref_dnll_per_doc_median.gemma4-redhat-fp8": (-0.0807, 0.0012),
    "G.ref_docs_positive_share.gemma4-redhat-fp8": (0.4422, 0.0019),
    "G.ref_dnll_per_doc_median.gemma4-gguf-bf16": (-0.0050, 0.0010),
    "G.ref_docs_positive_share.gemma4-gguf-bf16": (0.4922, 0.0020),
    "G.control_max_abs_lang_kl.qwen38-gguf-bf16": (0.0007, 0.0010),
    "G.control_pooled_kl.qwen38-gguf-bf16": (-0.0002, 0.0010),
    "G.control_token_rms.qwen38-gguf-bf16": (0.0247, 0.0010),
    "G.control_top1_disagree_pct.qwen38-gguf-bf16": (0.5601, 0.0021),
    "G.control_max_abs_lang_kl.gemma4-gguf-bf16": (0.0019, 0.0010),
    "G.control_pooled_kl.gemma4-gguf-bf16": (-0.0001, 0.0010),
    "G.control_token_rms.gemma4-gguf-bf16": (0.0806, 0.0012),
    "G.control_top1_disagree_pct.gemma4-gguf-bf16": (0.9112, 0.0028),
    "G.quant_negative_kl_cells": (0, 0),
    "G.quant_kl_ci_includes_zero_cells": (0, 0),
    "G.own_samples_per_lang_min": (50, 0),
    "G.own_tokens_per_lang_min": (9537, 0),
    "G.fid_hi_as_anp": (172, 0),
    "G.fid_de_as_gsw": (41, 0),
    "G.fid_hi_corrected.qwen38-bf16": (100.0000, 0.2010),
    "G.fid_hi_corrected.gemma4-bf16": (100.0000, 0.2010),
    "G.fid_corrected_max_abs_diff_vs_ref_pts": (13.3333, 0.0277),
    "G.identical_score_pairs": (0, 0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", type=Path, default=HERE / "results_raw")
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=EXP / "data")
    ap.add_argument("--print", action="store_true", help="print every value, assert nothing")
    a = ap.parse_args()
    log = a.log or a.results.parent / "qb.log"
    if not log.exists():
        print(f"[checks] no run log at {log}: log-derived checks are skipped")
        log = None
    S = load_seq(a.results)
    K = {}
    for b in REFS:   # resamples restarted per base model, as analyze.py --pooled and tables.py
        w = own_weights(S, REFS[b], np.random.default_rng(SEED))
        K.update(kl_boot(S, VLLM_Q[b] + GGUF_Q[b], w))
    sec_reproduce(S)
    sec_levels(S, K)
    sec_did(K)
    sec_gguf(K, log)
    sec_tail(S, K, a.data)
    sec_accuracy()
    sec_validity(S, a.results, log)
    bad = 0
    for name, val, exp, tol in RESULTS:
        if name in EXPECT and exp is None:
            exp, tol = EXPECT[name]
        shown = f"{val:.4f}" if isinstance(val, float) else str(val)
        if a.print or exp is None:
            print(f"{name:70s} {shown}")
            continue
        ok = (val == exp) if tol is None else abs(val - exp) <= tol
        if not ok:
            bad += 1
            print(f"FAIL {name}: got {shown}, expected {exp} +- {tol}")
    if not a.print:
        n = sum(1 for r in RESULTS if r[2] is not None or r[0] in EXPECT)
        print(f"[checks] {n - bad}/{n} asserted values match ({len(RESULTS)} computed)")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
