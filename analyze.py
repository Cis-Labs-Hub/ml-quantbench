"""ML-QuantBench analysis: per-language degradation of each checkpoint relative to its BF16 reference.

  python analyze.py --results results --ref qwen38-bf16 --variants qwen38-fp8,qwen38-nvidia-nvfp4,... --out report/qwen38

Metrics per (checkpoint, language), each with a 95% bootstrap interval (2,000 resamples of documents / responses /
items; paired, because every metric is a per-item difference against the same BF16 item):
  kl_own      KL(BF16 || quant) in nats per token on the BF16 model's own sampled responses: mean over response tokens
              of logp_bf16 - logp_quant (Monte-Carlo estimate; x ~ BF16)
  dnll_ref    extra negative log-likelihood (nats per token) on human reference text (WMT24++ documents), and
  dnll_rel    the same as a % of BF16's NLL. The documents are translations of the same English documents, so
              per-document totals are content-matched across languages
  dtop1       change in top-1 next-token accuracy on the reference text (points)
  d_<bench>   accuracy change in points on belebele / gmmlu_lite / include / mgsm (paired over items), and
  flip_<bench> share of items whose answer changed
  gap         kl_own(lang) / kl_own(en): how many times the English degradation each language suffers
Language-ID fidelity (share of greedy chat replies in the prompt's language) is read from fidelity_lid.parquet when
lid.py has produced it.

Since the follow-up control run (README.md, Controls: V1, V7, V9, V10) the default differs from run 1:
  * CIs for kl_own and gap resample prompts (both samples of a prompt together, V9), with an independent seeded random
    stream per metric family; accuracy CIs still resample items. --legacy-ci reproduces run 1 exactly (sample-level
    resampling, one shared stream; the committed results/report_*/summary.json files are byte-identical under it).
  * Reference-text metrics come from score_refbos.parquet (documents with the corrected BOS prefix) when the variant
    and its reference both have one; otherwise from score.parquet (run 1). The source is recorded per variant.
  * No gap for BF16 reference rows (engine controls, V7).
  * Fidelity accepts the verified LID siblings (lid.SIBLINGS) and is reported as a paired difference vs BF16. The
    column is printed only if some cell's CI excludes 0; otherwise it stays in summary.json only (V10).
  * --pooled --base B writes pooled.md / pooled.json: per-checkpoint pooled statistics (KL en, non-en mean, geo-gap,
    core median gap without translation prompts), paired difference-in-differences contrasts, the KV-cache and
    RedHat-NVFP4 decomposition tables, the within-prompt-kind tail table and BOS-corrected reference-text summaries.
Follow-up 2 (refchat.py): reference text inside the model's chat template (score_refchat.parquet) is a
separate metric family, never mixed with the raw one: dnll_refchat, dnll_rel_refchat, dtop1_refchat (own CI stream),
own columns in tables.md and an own section in pooled.md. Both follow-up reference files (score_refbos, score_refchat)
are used for a pair only if its BF16 reference passes the pre-registered validity rule (refchat.RULE) on that file;
otherwise the columns are reported as not measurable, with the reason (Gemma 4 it with <bos> + raw text: 10.43
nats/token, flat over position, fails).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from langs import CODES, INFO  # noqa: E402
import lid  # noqa: E402
import refchat as RC  # noqa: E402
import variants as VS  # noqa: E402

B = 2000
RNG_SEED = 0
BENCHES = ["belebele", "gmmlu_lite", "include", "mgsm"]


def boot_ratio(num, den, rng, b=B):
    """sum(num)/sum(den) with a percentile bootstrap over items (rows)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    if n == 0 or den.sum() == 0:
        return (math.nan, math.nan, math.nan)
    point = num.sum() / den.sum()
    idx = rng.integers(0, n, size=(b, n))
    bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return (point, *np.percentile(bs, [2.5, 97.5]))


def boot_mean(x, rng, b=B):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (math.nan, math.nan, math.nan)
    idx = rng.integers(0, len(x), size=(b, len(x)))
    return (x.mean(), *np.percentile(x[idx].mean(1), [2.5, 97.5]))


def seq_sums(df):
    """per sequence: (sum of logprobs, number of tokens, top-1 hits), NaN logprobs dropped."""
    out = {}
    for r in df.itertuples():
        lp = np.asarray(r.logprobs, float)
        t1 = np.asarray(r.top1, bool)
        ok = np.isfinite(lp)
        out[r.id] = (lp[ok].sum(), int(ok.sum()), int(t1[ok].sum()), r.lang, r.set)
    return out


def score_metrics(ref_dir, var_dir, rng):
    R = seq_sums(pd.read_parquet(ref_dir / "score.parquet"))
    V = seq_sums(pd.read_parquet(var_dir / "score.parquet"))
    rows = {}
    for lang in CODES:
        for st, key in (("own", "kl_own"), ("ref", "dnll_ref")):
            ids = [i for i, v in R.items() if v[3] == lang and v[4] == st and i in V and V[i][1] == v[1] and v[1] > 0]
            if not ids:
                continue
            diff = np.array([R[i][0] - V[i][0] for i in ids])  # = sum(logp_ref - logp_var) = extra NLL of var
            n = np.array([R[i][1] for i in ids])
            rows.setdefault(lang, {})[key] = boot_ratio(diff, n, rng)
            if st == "ref":
                nll = np.array([-R[i][0] for i in ids])
                p = boot_ratio(diff, nll, rng)
                rows[lang]["dnll_rel"] = tuple(100 * x for x in p)
                hits = np.array([V[i][2] - R[i][2] for i in ids])
                p = boot_ratio(hits, n, rng)
                rows[lang]["dtop1"] = tuple(100 * x for x in p)
                rows[lang]["ref_nll"] = float(nll.sum() / n.sum())
            else:
                rows[lang]["own_diff"] = (diff, n)
    return rows


def task_metrics(ref_dir, var_dir, rng):
    out = {}
    frames = []
    for f, bench_col in (("mc.parquet", "bench"), ("mgsm.parquet", None)):
        if (ref_dir / f).exists() and (var_dir / f).exists():
            r = pd.read_parquet(ref_dir / f)[["id", "lang", "correct"] + ([bench_col] if bench_col else [])]
            v = pd.read_parquet(var_dir / f)[["id", "correct"] + (["pred"] if True else [])]
            rp = pd.read_parquet(ref_dir / f)[["id", "pred"]]
            m = r.merge(rp, on="id").merge(v, on="id", suffixes=("_ref", "_var"))
            if not bench_col:
                m["bench"] = "mgsm"
            frames.append(m)
    if not frames:
        return out
    m = pd.concat(frames, ignore_index=True)
    for (lang, bench), g in m.groupby(["lang", "bench"]):
        d = g.correct_var.astype(float).values - g.correct_ref.astype(float).values
        p = boot_mean(d, rng)
        same = (g.pred_ref.astype(str).values == g.pred_var.astype(str).values)
        out.setdefault(lang, {})[f"d_{bench}"] = tuple(100 * x for x in p)
        out[lang][f"acc_{bench}"] = (100 * g.correct_var.mean(), 100 * g.correct_ref.mean())
        out[lang][f"flip_{bench}"] = 100 * (1 - same.mean())
        out[lang][f"n_{bench}"] = len(g)
    return out


def fidelity_metrics(ref_dir, var_dir):
    out = {}
    if not ((ref_dir / "fidelity_lid.parquet").exists() and (var_dir / "fidelity_lid.parquet").exists()):
        return out
    for tag, d in (("ref", ref_dir), ("var", var_dir)):
        f = pd.read_parquet(d / "fidelity_lid.parquet")
        f = f[f.kind != "translation"] if "kind" in f else f
        f = f[f.lid_det] if "lid_det" in f else f
        for lang, g in f.groupby("lang"):
            out.setdefault(lang, {})[f"fid_{tag}"] = 100 * g.lid_ok.mean()
    return out


def gap_ratios(score_rows, rng):
    """kl_own(lang)/kl_own(en) with independent bootstrap of both languages."""
    if "en" not in score_rows or "own_diff" not in score_rows["en"]:
        return {}
    de, ne = score_rows["en"]["own_diff"]
    out = {}
    for lang, r in score_rows.items():
        if "own_diff" not in r:
            continue
        d, n = r["own_diff"]
        i1 = rng.integers(0, len(d), size=(B, len(d)))
        i2 = rng.integers(0, len(de), size=(B, len(de)))
        num = d[i1].sum(1) / n[i1].sum(1)
        den = de[i2].sum(1) / ne[i2].sum(1)
        ratio = num / np.where(den > 0, den, np.nan)
        point = (d.sum() / n.sum()) / (de.sum() / ne.sum()) if de.sum() > 0 else math.nan
        out[lang] = (point, *np.nanpercentile(ratio, [2.5, 97.5]))
    return out


def analyze_legacy(results: Path, ref: str, variant: str):
    """Run 1 analysis, unchanged (--legacy-ci)."""
    rng = np.random.default_rng(RNG_SEED)
    rd, vd = results / ref, results / variant
    s = score_metrics(rd, vd, rng) if (vd / "score.parquet").exists() else {}
    t = task_metrics(rd, vd, rng)
    f = fidelity_metrics(rd, vd)
    g = gap_ratios(s, rng)
    langs = {}
    for lang in CODES:
        row = {}
        for src in (s, t, f):
            row.update({k: v for k, v in src.get(lang, {}).items() if k != "own_diff"})
        if lang in g:
            row["gap"] = g[lang]
        if row:
            langs[lang] = row
    return langs


def fmt_ci(v, nd=3, pct=False):
    if v is None or (isinstance(v, tuple) and not np.isfinite(v[0])):
        return "–"
    p, lo, hi = v
    return f"{p:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def summarize_variant(langs):
    """headline numbers for one checkpoint."""
    en = langs.get("en", {})
    non = [l for l in langs if l != "en" and "kl_own" in langs[l]]
    gaps = [langs[l]["gap"] for l in non if "gap" in langs[l]]
    out = {"kl_own_en": en.get("kl_own", (math.nan,))[0],
           "kl_own_nonen_median": float(np.median([langs[l]["kl_own"][0] for l in non])) if non else math.nan,
           "gap_median": float(np.median([x[0] for x in gaps])) if gaps else math.nan,
           "n_lang_gap_ge2_ci": sum(1 for x in gaps if x[1] >= 2.0),
           "worst": sorted(((langs[l]["kl_own"][0], l) for l in non), reverse=True)[:5]}
    for b in BENCHES:
        k = f"d_{b}"
        vals = {l: langs[l][k] for l in langs if k in langs[l]}
        if vals:
            out[f"{k}_en"] = vals.get("en", (math.nan,))[0]
            out[f"{k}_nonen_mean"] = float(np.mean([v[0] for l, v in vals.items() if l != "en"]))
            out[f"{k}_n_lang_le_-3"] = sum(1 for l, v in vals.items() if l != "en" and v[0] <= -3)
    return out


def render_legacy(ref, variants, per):
    L = [f"# ML-QuantBench: {ref} vs quantized checkpoints", ""]
    L += ["## Summary", "", "| Checkpoint | KL en | KL non-en (median) | gap (median x en) | langs with gap >= 2x (CI) | "
          "Belebele Δ en / non-en | Global-MMLU-Lite Δ en / non-en | INCLUDE Δ non-en | MGSM Δ en / non-en |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in variants:
        s = summarize_variant(per[v])
        f = lambda k: f"{s.get(k, math.nan):+.1f}" if np.isfinite(s.get(k, math.nan)) else "–"
        L.append(f"| {v} | {s['kl_own_en']:.4f} | {s['kl_own_nonen_median']:.4f} | {s['gap_median']:.2f} | "
                 f"{s['n_lang_gap_ge2_ci']} | {f('d_belebele_en')} / {f('d_belebele_nonen_mean')} | "
                 f"{f('d_gmmlu_lite_en')} / {f('d_gmmlu_lite_nonen_mean')} | {f('d_include_nonen_mean')} | "
                 f"{f('d_mgsm_en')} / {f('d_mgsm_nonen_mean')} |")
    for v in variants:
        L += ["", f"## {v}", "", "| Language | KL own (nats/tok) | gap vs en | ΔNLL ref (%) | Δtop-1 (pts) | Belebele Δ | "
              "GMMLU-Lite Δ | INCLUDE Δ | MGSM Δ | Fidelity (var / bf16) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lang in CODES:
            r = per[v].get(lang)
            if not r:
                continue
            fid = f"{r['fid_var']:.0f}% / {r['fid_ref']:.0f}%" if "fid_var" in r else "–"
            L.append(f"| {INFO[lang]['name']} (`{lang}`) | {fmt_ci(r.get('kl_own'), 4)} | {fmt_ci(r.get('gap'), 2)} | "
                     f"{fmt_ci(r.get('dnll_rel'), 2)} | {fmt_ci(r.get('dtop1'), 2)} | {fmt_ci(r.get('d_belebele'), 1)} | "
                     f"{fmt_ci(r.get('d_gmmlu_lite'), 1)} | {fmt_ci(r.get('d_include'), 1)} | {fmt_ci(r.get('d_mgsm'), 1)} | {fid} |")
    return "\n".join(L) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x




# ====================================================================== follow-up analysis (the default)
POOL_SEED = 20261201                      # the seed of results/checks.py
STREAMS = {"own": 1, "ref": 2, "task": 3, "gap": 4, "fid": 5, "refchat": 6}
NON = list(range(1, len(CODES)))          # CODES[0] == "en"
CORE = CODES[1:20]                        # ML-SpecBench languages other than English: same prompt mix as English
# Run 1 wrote these bases' reference documents without the BOS their models need (V1): their score.parquet ref rows
# are never used; only score_refbos.parquet is.
RUN1_REF_INVALID = {"gemma4"}


def stream(name):
    """Independent, reproducible random stream per metric family, identical for every variant (so adding a variant or
    a metric never shifts another's CI)."""
    return np.random.default_rng([RNG_SEED, STREAMS[name]])


def prompt_of(ids):
    """Bootstrap cluster of each sequence: own samples are '<prompt id>#s<k>'; documents and items are their own."""
    return np.array([str(i).rsplit("#", 1)[0] for i in ids])


def boot_ratio_clustered(num, den, clusters, rng, b=B):
    """sum(num)/sum(den); percentile bootstrap resampling whole clusters (README.md, Controls: V9)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() == 0:
        return (math.nan, math.nan, math.nan)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    cn, cd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    idx = rng.integers(0, len(uniq), size=(b, len(uniq)))
    bs = cn[idx].sum(1) / np.maximum(cd[idx].sum(1), 1e-12)
    return (num.sum() / den.sum(), *np.percentile(bs, [2.5, 97.5]))


def base_of(name):
    try:
        return VS.info(name)["base"]
    except (ValueError, KeyError):
        return name.split("-")[0]


def is_reference(name):
    try:
        return VS.is_reference(name)
    except ValueError:
        return name.split("@")[0].endswith("-bf16")


_RULE_CACHE = {}


def bf16_rule(d, fname):
    """(ok, stats, reasons) of the pre-registered validity rule on a BF16 run's follow-up reference file (document
    tokens from position 0); cached per file."""
    f = d / fname
    key = (str(f), f.stat().st_mtime_ns)
    if key not in _RULE_CACHE:
        st = RC.stats_from_parquet(f, first_pos=0)
        ok, why = RC.rule(st)
        _RULE_CACHE[key] = (ok, st, why)
    return _RULE_CACHE[key]


def ref_source_reason(ref_dir, var_dir, mode="auto"):
    """(file the reference-text metrics of this pair come from or None, reason when None)."""
    has = lambda d: (d / "score_refbos.parquet").exists()
    if mode == "none":
        return None, "not requested"
    if mode in ("auto", "refbos") and has(ref_dir) and has(var_dir):
        ok, st, why = bf16_rule(ref_dir, "score_refbos.parquet")
        if not ok:
            return None, (f"BOS-corrected documents fail the validity rule on {ref_dir.name} "
                          f"(NLL {st['nll']:.2f} nats/token; {'; '.join(why['fails'])}): not measurable")
        return "score_refbos.parquet", None
    if mode == "refbos" or has(ref_dir) or has(var_dir):   # one side corrected, the other not: not comparable
        return None, "no BOS-corrected scores on both sides"
    if base_of(var_dir.name) in RUN1_REF_INVALID and mode == "auto":
        return None, "run-1 documents without BOS are invalid for this model (V1)"
    return "score.parquet", None


def ref_text_source(ref_dir, var_dir, mode="auto"):
    """Which file the reference-text metrics of this pair come from (None = not reported)."""
    return ref_source_reason(ref_dir, var_dir, mode)[0]


def refchat_source(ref_dir, var_dir):
    """(score_refchat.parquet or None, reason): both sides scored and the BF16 reference passes the rule."""
    f = "score_refchat.parquet"
    if not ((ref_dir / f).exists() and (var_dir / f).exists()):
        return None, "no chat-wrapped scores on both sides"
    ok, st, why = bf16_rule(ref_dir, f)
    if not ok:
        return None, f"chat-wrapped documents fail the validity rule on {ref_dir.name} (NLL {st['nll']:.2f}): not measurable"
    return f, None


def ref_pair_metrics(ref_dir, var_dir, src, rng, sfx=""):
    """ΔNLL, ΔNLL % and Δtop-1 per language on one reference file, paired by document (same scored length)."""
    RR = seq_sums(pd.read_parquet(ref_dir / src))
    VR = seq_sums(pd.read_parquet(var_dir / src))
    rows = {}
    for lang in CODES:
        ids = [i for i, v in RR.items() if v[3] == lang and v[4] == "ref" and i in VR and VR[i][1] == v[1] and v[1] > 0]
        if ids:
            diff = np.array([RR[i][0] - VR[i][0] for i in ids])
            n = np.array([RR[i][1] for i in ids])
            nll = np.array([-RR[i][0] for i in ids])
            hits = np.array([VR[i][2] - RR[i][2] for i in ids])
            rows[lang] = {f"dnll_ref{sfx}": boot_ratio(diff, n, rng),
                          f"dnll_rel{sfx}": tuple(100 * x for x in boot_ratio(diff, nll, rng)),
                          f"dtop1{sfx}": tuple(100 * x for x in boot_ratio(hits, n, rng)),
                          f"ref_nll{sfx}": float(nll.sum() / n.sum())}
    return rows


def score_metrics_v2(ref_dir, var_dir, ref_src, chat_src=None):
    rng_own, rng_ref = stream("own"), stream("ref")
    R = seq_sums(pd.read_parquet(ref_dir / "score.parquet"))
    V = seq_sums(pd.read_parquet(var_dir / "score.parquet"))
    RR = VR = {}
    if ref_src:
        RR = seq_sums(pd.read_parquet(ref_dir / ref_src))
        VR = seq_sums(pd.read_parquet(var_dir / ref_src))
    rows = {}
    for lang in CODES:
        ids = [i for i, v in R.items() if v[3] == lang and v[4] == "own" and i in V and V[i][1] == v[1] and v[1] > 0]
        if ids:
            diff = np.array([R[i][0] - V[i][0] for i in ids])
            n = np.array([R[i][1] for i in ids])
            cl = prompt_of(ids)
            rows.setdefault(lang, {})["kl_own"] = boot_ratio_clustered(diff, n, cl, rng_own)
            rows[lang]["own_diff"] = (diff, n, cl)
        ids = [i for i, v in RR.items() if v[3] == lang and v[4] == "ref" and i in VR and VR[i][1] == v[1] and v[1] > 0]
        if ids:
            diff = np.array([RR[i][0] - VR[i][0] for i in ids])
            n = np.array([RR[i][1] for i in ids])
            nll = np.array([-RR[i][0] for i in ids])
            hits = np.array([VR[i][2] - RR[i][2] for i in ids])
            r = rows.setdefault(lang, {})
            r["dnll_ref"] = boot_ratio(diff, n, rng_ref)
            r["dnll_rel"] = tuple(100 * x for x in boot_ratio(diff, nll, rng_ref))
            r["dtop1"] = tuple(100 * x for x in boot_ratio(hits, n, rng_ref))
            r["ref_nll"] = float(nll.sum() / n.sum())
    if chat_src:
        for lang, r in ref_pair_metrics(ref_dir, var_dir, chat_src, stream("refchat"), "_refchat").items():
            rows.setdefault(lang, {}).update(r)
    return rows


def gap_ratios_v2(score_rows):
    """kl_own(lang)/kl_own(en); both languages resampled by prompt, independently."""
    if "en" not in score_rows or "own_diff" not in score_rows["en"]:
        return {}
    rng = stream("gap")
    de, ne, ce = score_rows["en"]["own_diff"]

    def boot(d, n, c):
        uniq, inv = np.unique(c, return_inverse=True)
        cd_, cn_ = np.bincount(inv, weights=d), np.bincount(inv, weights=n)
        idx = rng.integers(0, len(uniq), size=(B, len(uniq)))
        return cd_[idx].sum(1) / cn_[idx].sum(1)
    out = {}
    for lang, r in score_rows.items():
        if "own_diff" not in r:
            continue
        d, n, c = r["own_diff"]
        num, den = boot(d, n, c), boot(de, ne, ce)
        ratio = num / np.where(den > 0, den, np.nan)
        point = (d.sum() / n.sum()) / (de.sum() / ne.sum()) if de.sum() > 0 else math.nan
        out[lang] = (point, *np.nanpercentile(ratio, [2.5, 97.5]))
    return out


def lid_frame(d):
    f = pd.read_parquet(d / "fidelity_lid.parquet")
    f = f[f.kind != "translation"].copy()
    f["ok"] = [lid.in_language(l, g) for l, g in zip(f.lid, f.lang)]  # verified siblings accepted (lid.SIBLINGS)
    return f[["id", "lang", "lid_det", "ok"]]


def fidelity_metrics_v2(ref_dir, var_dir):
    """Paired change in the share of in-language replies (points), over prompts determinable on both sides."""
    out = {}
    if not ((ref_dir / "fidelity_lid.parquet").exists() and (var_dir / "fidelity_lid.parquet").exists()):
        return out
    rng = stream("fid")
    m = lid_frame(ref_dir).merge(lid_frame(var_dir), on=["id", "lang"], suffixes=("_r", "_v"))
    m = m[m.lid_det_r & m.lid_det_v]
    for lang in CODES:
        g = m[m.lang == lang]
        if len(g):
            d = 100 * (g.ok_v.astype(float).values - g.ok_r.astype(float).values)
            out[lang] = {"fid_ref": 100 * g.ok_r.mean(), "fid_var": 100 * g.ok_v.mean(),
                         "fid_diff": boot_mean(d, rng), "n_fid": len(g)}
    return out


def analyze(results: Path, ref: str, variant: str, ref_text="auto"):
    """Per-language metrics of one variant against its reference. Returns (per-language dict, metadata)."""
    rd, vd = results / ref, results / variant
    src, why = ref_source_reason(rd, vd, ref_text) if (vd / "score.parquet").exists() else (None, "no score.parquet")
    csrc, cwhy = refchat_source(rd, vd) if ref_text != "none" else (None, "not requested")
    s = score_metrics_v2(rd, vd, src, csrc) if (vd / "score.parquet").exists() else {}
    t = task_metrics(rd, vd, stream("task"))
    f = fidelity_metrics_v2(rd, vd)
    g = {} if is_reference(variant) else gap_ratios_v2(s)
    langs = {}
    for lang in CODES:
        row = {}
        for src_ in (s, t, f):
            row.update({k: v for k, v in src_.get(lang, {}).items() if k != "own_diff"})
        if lang in g:
            row["gap"] = g[lang]
        if row:
            langs[lang] = row
    return langs, {"ref_text_source": src, "ref_text_reason": why, "ref_chat_source": csrc, "ref_chat_reason": cwhy,
                   "reference_row": is_reference(variant)}


def fid_significant(langs):
    return [l for l, r in langs.items() if "fid_diff" in r and np.isfinite(r["fid_diff"][1])
            and (r["fid_diff"][1] > 0 or r["fid_diff"][2] < 0)]


def render(ref, variants, per, metas):
    show_fid = any(fid_significant(per[v]) for v in variants)
    show_chat = any(metas[v].get("ref_chat_source") for v in variants)
    L = [f"# ML-QuantBench: {ref} vs quantized checkpoints", "",
         "KL and gap CIs resample prompts (both samples of a prompt together); accuracy CIs resample items. "
         "Reference rows (BF16 in another engine) have no gap: it is a ratio of noise.", ""]
    L += ["## Summary", "", "| Checkpoint | KL en | KL non-en (median) | gap (median x en) | langs with gap >= 2x (CI) | "
          "Belebele Δ en / non-en | Global-MMLU-Lite Δ en / non-en | INCLUDE Δ non-en | MGSM Δ en / non-en |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in variants:
        s = summarize_variant(per[v])
        f = lambda k: f"{s.get(k, math.nan):+.1f}" if np.isfinite(s.get(k, math.nan)) else "–"
        ref_row = metas[v]["reference_row"]
        gap = "–" if ref_row or not np.isfinite(s["gap_median"]) else f"{s['gap_median']:.2f}"
        ngap = "–" if ref_row else str(s["n_lang_gap_ge2_ci"])
        kl = lambda x: f"{x:.4f}" if np.isfinite(x) else "–"
        L.append(f"| {v} | {kl(s['kl_own_en'])} | {kl(s['kl_own_nonen_median'])} | {gap} | {ngap} | "
                 f"{f('d_belebele_en')} / {f('d_belebele_nonen_mean')} | "
                 f"{f('d_gmmlu_lite_en')} / {f('d_gmmlu_lite_nonen_mean')} | {f('d_include_nonen_mean')} | "
                 f"{f('d_mgsm_en')} / {f('d_mgsm_nonen_mean')} |")
    if not show_fid:
        L += ["", "Reply-language fidelity: no language of any checkpoint differs from BF16 beyond its 95% CI "
                  "(paired over prompts, verified LID siblings accepted); per-cell values are in summary.json only."]
    for v in variants:
        src = metas[v]["ref_text_source"]
        note = {"score_refbos.parquet": "reference text: BOS-corrected documents (score_refbos.parquet)",
                "score.parquet": "reference text: run-1 documents (score.parquet)",
                None: f"reference text: not reported for this pair ({metas[v].get('ref_text_reason')})"}[src]
        if show_chat:
            note += "; reference text in the chat template: " + (
                "score_refchat.parquet" if metas[v].get("ref_chat_source")
                else f"not reported ({metas[v].get('ref_chat_reason')})")
        head = "| Language | KL own (nats/tok) | gap vs en | ΔNLL ref (%) | Δtop-1 (pts) | " + \
               ("ΔNLL ref-chat (%) | Δtop-1 ref-chat (pts) | " if show_chat else "") + \
               "Belebele Δ | GMMLU-Lite Δ | INCLUDE Δ | MGSM Δ |" + (" Fidelity Δ (pts) |" if show_fid else "")
        L += ["", f"## {v}", "", f"_{note}_", "", head, "|---|" + "---:|" * (8 + 2 * show_chat + show_fid)]
        for lang in CODES:
            r = per[v].get(lang)
            if not r:
                continue
            chat = (f"{fmt_ci(r.get('dnll_rel_refchat'), 2)} | {fmt_ci(r.get('dtop1_refchat'), 2)} | "
                    if show_chat else "")
            line = (f"| {INFO[lang]['name']} (`{lang}`) | {fmt_ci(r.get('kl_own'), 4)} | {fmt_ci(r.get('gap'), 2)} | "
                    f"{fmt_ci(r.get('dnll_rel'), 2)} | {fmt_ci(r.get('dtop1'), 2)} | {chat}{fmt_ci(r.get('d_belebele'), 1)} | "
                    f"{fmt_ci(r.get('d_gmmlu_lite'), 1)} | {fmt_ci(r.get('d_include'), 1)} | {fmt_ci(r.get('d_mgsm'), 1)} |")
            if show_fid:
                line += f" {fmt_ci(r.get('fid_diff'), 1)} |"
            L.append(line)
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------------------------- pooled statistics
CONTRASTS = {
    # (A, B, why): DiD(A, B) = geo-gap(A) / geo-gap(B); > 1 means A penalises non-English relatively more than B
    "qwen38": [
        ("qwen38-radixark-nvfp4", "qwen38-nvidia-nvfp4", "English vs ~14% multilingual calibration (pre-registered)"),
        ("qwen38-radixark-nvfp4@kvbf16", "qwen38-nvidia-nvfp4", "same, both with a BF16 KV cache"),
        ("qwen38-unsloth-nvfp4", "qwen38-nvidia-nvfp4", "undocumented vs multilingual calibration"),
        ("qwen38-unsloth-nvfp4@kvbf16", "qwen38-nvidia-nvfp4", "same, both with a BF16 KV cache"),
        ("qwen38-fp8", "qwen38-nvidia-nvfp4", "data-free vs multilingual"),
        ("qwen38-radixark-nvfp4", "qwen38-radixark-nvfp4@kvbf16", "KV cache effect: FP8 (scale 1.0) vs BF16"),
        ("qwen38-unsloth-nvfp4", "qwen38-unsloth-nvfp4@kvbf16", "KV cache effect: FP8 (calibrated) vs BF16"),
    ],
    "gemma4": [
        ("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4", "English-only vs mostly-English calibration (pre-registered)"),
        ("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4@kvbf16", "same, nvidia with a BF16 KV cache like RedHat"),
        ("gemma4-redhat-fp8", "gemma4-nvidia-nvfp4", "data-free vs mostly English"),
        ("gemma4-unsloth-udq4km", "gemma4-nvidia-nvfp4", "imatrix GGUF vs NVFP4 (cross-engine, same samples)"),
        ("gemma4-nvidia-nvfp4", "gemma4-nvidia-nvfp4@kvbf16", "KV cache effect: FP8 (scale 1.0) vs BF16"),
        ("gemma4-redhat-nvfp4", "gemma4-redhat-nvfp4@w4a16", "activation quantization: W4A4 vs W4A16, same weights"),
        ("gemma4-redhat-nvfp4@w4a16", "gemma4-redhat-nvfp4-dqfused",
         "Marlin W4A16 vs offline-dequantized BF16 with the same fused scales (should be ~1)"),
        ("gemma4-redhat-nvfp4-dqfused", "gemma4-redhat-nvfp4-dq", "vLLM fused-scale rule vs per-projection scales"),
        ("gemma4-redhat-nvfp4-dq", "gemma4-nvidia-nvfp4@kvbf16", "RedHat weight error alone vs nvidia (BF16 KV)"),
    ],
}
CALIB_LANGS = {"qwen38": ("qwen38-radixark-nvfp4", "qwen38-nvidia-nvfp4", ["de", "es", "fr", "ja", "zh"])}
DECOMP = {"gemma4": ["gemma4-redhat-nvfp4-dq", "gemma4-redhat-nvfp4-dqfused", "gemma4-redhat-nvfp4@w4a16",
                     "gemma4-redhat-nvfp4"]}


def load_seq_frame(d, fname="score.parquet"):
    s = pd.read_parquet(d / fname)
    slp, n, t1, first = [], [], [], []
    for lp, top in zip(s.logprobs, s.top1):
        lp = np.asarray(lp, float)
        ok = np.isfinite(lp)
        slp.append(lp[ok].sum()); n.append(int(ok.sum())); t1.append(int(np.asarray(top, bool)[ok].sum()))
        first.append(lp[0] if len(lp) else np.nan)
    return pd.DataFrame({"lang": s.lang.values, "set": s.set.values, "slp": slp, "n": n, "top1": t1, "first": first},
                        index=s.id.values)


def sample_anchor(name, own, base):
    """The vLLM BF16 run whose own samples this variant scored (run 1's '<base>-bf16', or '<base>-bf16@regen' if the
    follow-up had to regenerate them), decided by content: same sample ids and same response-token counts."""
    o = own[name]
    for c in (f"{base}-bf16", f"{base}-bf16@regen"):
        if c in own and len(own[c]) and o.index.equals(own[c].index) and (o.n.values == own[c].n.values).all():
            return c
        if c in own and len(own[c]) and set(o.index) == set(own[c].index) \
                and (o.loc[own[c].index].n.values == own[c].n.values).all():
            return c
    return None


def discover(results: Path, base: str):
    out = []
    for d in sorted(results.iterdir()):
        if not (d / "score.parquet").exists():
            continue
        try:
            if VS.info(d.name)["base"] == base:
                out.append(d.name)
        except (ValueError, KeyError):
            continue
    return out


def ref_for(name, avail, keys):
    """The reference a variant is compared with: the BF16 GGUF for GGUF quants, vLLM BF16 otherwise (also for the
    GGUF BF16 engine control), scored on the same BF16 samples (keys: sample anchor per variant)."""
    i = VS.info(name)
    b = i["base"]
    if name in (f"{b}-bf16", f"{b}-bf16@regen"):
        return None
    if i["runtime"] == "gguf" and not name.startswith(f"{b}-gguf-bf16"):
        cands = [f"{b}-gguf-bf16"]
    else:
        cands = [f"{b}-bf16", f"{b}-bf16@regen"]
    for c in cands:
        if c in avail and keys.get(c) is not None and keys[c] == keys.get(name):
            return c
    return None


def own_weights(own_ref, rng):
    """Per language: (sequence ids, W[(B+1), nseq]) prompt-cluster bootstrap weights; row 0 = point estimate."""
    out = []
    for lang in CODES:
        ids = own_ref.index[own_ref.lang == lang]
        cl = prompt_of(ids)
        uniq = np.unique(cl)
        pick = rng.integers(0, len(uniq), (B, len(uniq)))
        W = np.zeros((B, len(ids)))
        for c, u in enumerate(uniq):
            W[:, cl == u] += (pick == c).sum(1)[:, None]
        out.append((ids, np.vstack([np.ones(len(ids)), W])))
    return out


def kl_matrix(own_ref, own_var, weights):
    M = np.zeros((B + 1, len(CODES)))
    for j, (ids, W) in enumerate(weights):
        d = own_ref.loc[ids].slp.values - own_var.loc[ids].slp.values
        n = own_ref.loc[ids].n.values.astype(float)
        M[:, j] = (W @ d) / np.maximum(W @ n, 1e-12)
    return M


def geo_gap(M):
    return np.exp(np.log(np.clip(M[:, NON], 1e-12, None)).mean(1) - np.log(np.clip(M[:, 0], 1e-12, None)))


def ci(x):
    return [float(x[0]), *map(float, np.percentile(x[1:], [2.5, 97.5]))]


def prompt_kinds(data: Path):
    f = data / "chat_prompts.jsonl"
    if not f.exists():
        return None
    return {r["id"]: r["kind"] for r in (json.loads(l) for l in f.open(encoding="utf-8") if l.strip())}


def pooled(results: Path, base: str, data: Path, variants=None):
    names = variants or discover(results, base)
    frames = {v: load_seq_frame(results / v) for v in names}
    own = {v: f[f.set == "own"] for v, f in frames.items()}
    keys = {v: sample_anchor(v, own, base) for v in names}
    refs = {v: ref_for(v, names, keys) for v in names}
    out = {"base": base, "variants": {}, "contrasts": [], "skipped": {}}
    # paired bootstrap weights per BF16 sample set, from the vLLM BF16 reference's own ids
    weights, K = {}, {}
    for v in names:
        r = refs[v]
        if r is None:
            if keys[v] is None:
                out["skipped"][v] = "own samples match no BF16 reference run"
            continue
        o_r, o_v = own[r], own[v]
        if not o_r.index.isin(o_v.index).all() or (o_v.loc[o_r.index].n.values != o_r.n.values).any():
            out["skipped"][v] = f"own-sample token counts differ from {r}: not the same samples"
            continue
        k = keys[v]
        if k not in weights:
            weights[k] = own_weights(own[k], np.random.default_rng(POOL_SEED))
        K[v] = kl_matrix(o_r, o_v, weights[k])
    kinds = prompt_kinds(data)
    for v, M in K.items():
        row = {"ref": refs[v], "samples_of": keys[v], "reference_row": is_reference(v),
               "kl_en": float(M[0, 0]), "kl_nonen_mean": float(M[0, NON].mean()),
               "kl_en_ci": ci(M[:, 0]), "kl_nonen_mean_ci": ci(M[:, NON].mean(1)),
               "max_abs_lang_kl": float(np.abs(M[0]).max())}
        if not row["reference_row"]:
            row["geo_gap"] = ci(geo_gap(M))
            row["core_median_gap_all_kinds"] = float(np.median(M[0, 1:20]) / M[0, 0])
            if kinds:
                o = own[refs[v]].copy()
                o["kind"] = [kinds.get(i.rsplit("#", 1)[0]) for i in o.index]
                o["d"] = o.slp - own[v].loc[o.index].slp
                b_ = o[o.kind != "translation"].groupby("lang")[["d", "n"]].sum()
                klb = b_.d / b_.n
                row["core_median_gap_no_translation"] = float(np.median(klb[CORE]) / klb["en"])
                row["tail"] = tail_stats(o)
        out["variants"][v] = row
    def pair(a, b):
        """(a', b') on the same BF16 samples; an untagged checkpoint may stand in for its '@regen' rescoring."""
        alts = lambda x: [x] + ([f"{x}@regen"] if "@" not in x else [])
        for a_ in alts(a):
            for b_ in alts(b):
                if a_ in K and b_ in K and keys[a_] == keys[b_]:
                    return a_, b_
        if any(x in K for x in alts(a)) and any(x in K for x in alts(b)):
            out["skipped"][f"{a} vs {b}"] = "different BF16 sample sets: not paired"
        return None

    # paired contrasts (same sample set only)
    for a, b, why in CONTRASTS.get(base, []):
        ab = pair(a, b)
        if ab is None:
            continue
        a, b = ab
        A, Bm = K[a], K[b]
        out["contrasts"].append({"a": a, "b": b, "why": why, "did": ci(geo_gap(A) / geo_gap(Bm)),
                                 "ratio_en": ci(A[:, 0] / Bm[:, 0]),
                                 "ratio_nonen": ci(A[:, NON].mean(1) / Bm[:, NON].mean(1))})
    if base in CALIB_LANGS:
        a0, b0, cal = CALIB_LANGS[base]
        for a1 in (a0, f"{a0}@kvbf16"):
            ab = pair(a1, b0)
            if ab:
                a_, b = ab
                idx = {l: i for i, l in enumerate(CODES)}
                c = [idx[l] for l in cal]
                o = [i for l, i in idx.items() if l != "en" and l not in cal]
                r = K[a_] / K[b]
                gm = lambda cols: np.exp(np.log(np.clip(r[:, cols], 1e-12, None)).mean(1))
                out.setdefault("calib_lang_test", []).append({"a": a_, "b": b, "calib_langs": cal,
                                                              "did": ci(gm(c) / gm(o))})
    dec = [v for v in DECOMP.get(base, [])[:-1] if v in K]
    w4a4 = DECOMP[base][-1] if base in DECOMP else None
    if dec and w4a4:
        w4a4 = (pair(dec[0], w4a4) or (None, None))[1]
        dec = dec + [w4a4] if w4a4 else []
    if w4a4 in K and len(dec) > 1:
        out["decomposition"] = [{"variant": v, "kl_en": float(K[v][0, 0]), "kl_nonen_mean": float(K[v][0, NON].mean()),
                                 "nonen_ratio_to_w4a4": ci(K[v][:, NON].mean(1) / K[w4a4][:, NON].mean(1)),
                                 "en_ratio_to_w4a4": ci(K[v][:, 0] / K[w4a4][:, 0])}
                                for v in dec if keys[v] == keys[w4a4]]
    out["ref_text"] = ref_text_pooled(results, names, refs, frames)
    out["ref_chat"] = ref_text_pooled(results, names, refs, frames, "score_refchat.parquet")
    dec = results / "refchat_decision.json"
    if base == "gemma4" and dec.exists():
        out["ref_chat"]["decision"] = json.loads(dec.read_text())
    return out


def tail_stats(o):
    """Within-prompt-kind tail (V2): on Dolly 'instruct' prompts (every language has them), KL of zu and is relative to
    the core-language median, their ranks among 30 languages, and the same per nat of BF16 entropy."""
    a = o[o.kind == "instruct"].groupby("lang")[["d", "n", "slp"]].sum()
    if not {"zu", "is", "en"} <= set(a.index):
        return None
    kl, h = a.d / a.n, -a.slp / a.n
    rk = kl.rank(ascending=False)
    med, per_h = float(np.median(kl[CORE])), float(np.median(kl[CORE] / h[CORE]))
    return {"zu_over_core": float(kl["zu"] / med), "is_over_core": float(kl["is"] / med),
            "zu_rank": int(rk["zu"]), "is_rank": int(rk["is"]), "both_top3": bool(rk["zu"] <= 3 and rk["is"] <= 3),
            "zu_per_entropy_over_core": float((kl["zu"] / h["zu"]) / per_h),
            "is_per_entropy_over_core": float((kl["is"] / h["is"]) / per_h)}


def ref_text_pooled(results, names, refs, frames, fname="score_refbos.parquet"):
    """Follow-up reference-text summary (score_refbos or score_refchat): BF16 NLL, position profile and the validity
    rule per BF16 run, and per-checkpoint ΔNLL / Δtop-1 means for pairs whose BF16 reference passes the rule."""
    out = {"file": fname, "bf16": {}, "variants": {}, "not_measurable": {}}
    rb = {v: load_seq_frame(results / v, fname) for v in names if (results / v / fname).exists()}
    for v, f in rb.items():
        if is_reference(v):
            r = f[f.set == "ref"]
            ok, st, why = bf16_rule(results / v, fname)
            out["bf16"][v] = {"nll_per_token": float(-r.slp.sum() / r.n.sum()),
                              "first_token_nll": float(-np.nanmean(r["first"].values)), "docs": int(len(r)),
                              "by_position": [b["nll"] for b in st["buckets"]], "late_over_early": why["late_over_early"],
                              "top1": st["top1"], "rule_ok": ok, "rule_fails": why["fails"]}
    for v in names:
        r = refs.get(v)
        if r is None or v not in rb or r not in rb:
            continue
        if not out["bf16"].get(r, {}).get("rule_ok"):
            out["not_measurable"][v] = f"{r} fails the validity rule on {fname}"
            continue
        R, V = rb[r], rb[v]
        R = R[R.set == "ref"]
        V = V.loc[R.index]
        ok = (V.n.values == R.n.values)
        g = pd.DataFrame({"lang": R.lang, "d": R.slp - V.slp, "n": R.n, "nll": -R.slp, "h": V.top1 - R.top1})[ok]
        a = g.groupby("lang")[["d", "n", "nll", "h"]].sum()
        rel = 100 * a.d / a.nll
        top = 100 * a.h / a.n
        non = [l for l in a.index if l != "en"]
        out["variants"][v] = {"ref": r, "dnll_rel_en": float(rel.get("en", np.nan)),
                              "dnll_rel_nonen_mean": float(rel[non].mean()),
                              "dtop1_nonen_mean": float(top[non].mean()), "docs": int(ok.sum())}
    return out


def report_groups(results: Path, base: str):
    """Per-variant table groups for run_followup.sh: (reference, out-dir suffix, variants). Each variant goes to the
    reference it is paired with (ref_for): vLLM BF16, the BF16 GGUF, or the regenerated-sample BF16."""
    names = discover(results, base)
    frames = {v: load_seq_frame(results / v) for v in names}
    own = {v: f[f.set == "own"] for v, f in frames.items()}
    keys = {v: sample_anchor(v, own, base) for v in names}
    groups = {}
    for v in names:
        r = ref_for(v, names, keys)
        if r is None and len(own[v]) == 0 and v not in (f"{base}-bf16", f"{base}-bf16@regen"):
            r = f"{base}-gguf-bf16" if VS.info(v)["runtime"] == "gguf" and v != f"{base}-gguf-bf16" else f"{base}-bf16"
        if r is not None:
            groups.setdefault(r, []).append(v)
    suffix = {f"{base}-bf16": "", f"{base}-gguf-bf16": "_gguf", f"{base}-bf16@regen": "_regen"}
    return [(r, suffix[r], vs) for r, vs in groups.items()]


def render_pooled(P):
    f = lambda x, nd=2: "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"
    fc = lambda c, nd=2: "–" if not c else f"{c[0]:.{nd}f} [{c[1]:.{nd}f}, {c[2]:.{nd}f}]"
    L = [f"# ML-QuantBench pooled statistics: {P['base']}", "",
         "KL in mnat/token. CIs: 95% percentile, 2,000 resamples, stratified by language, resampling prompts (both "
         "samples together), identical resamples for every checkpoint on the same BF16 samples (paired). geo-gap = "
         "geometric mean over the 29 non-English languages of KL(lang)/KL(en); core gap = median over the 19 core "
         "languages of KL(lang)/KL(en) without translation prompts.", "",
         "## Checkpoints", "", "| Checkpoint | vs | KL en | KL non-en (mean) | geo-gap [95% CI] | core gap | core gap, all kinds |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for v, r in P["variants"].items():
        if r["reference_row"]:
            L.append(f"| {v} (engine control) | {r['ref']} | {f(1000 * r['kl_en'], 1)} | {f(1000 * r['kl_nonen_mean'], 1)} "
                     f"| – | – | – |")
        else:
            L.append(f"| {v} | {r['ref']} | {f(1000 * r['kl_en'], 1)} | {f(1000 * r['kl_nonen_mean'], 1)} | "
                     f"{fc(r['geo_gap'])} | {f(r.get('core_median_gap_no_translation'))} | "
                     f"{f(r['core_median_gap_all_kinds'])} |")
    if P["contrasts"]:
        L += ["", "## Paired contrasts (difference in differences)", "",
              "DiD(A, B) = geo-gap(A) / geo-gap(B); > 1 means A penalises non-English relatively more than B.", "",
              "| A | B | Why | KL ratio en | KL ratio non-en | DiD [95% CI] |", "|---|---|---|---:|---:|---:|"]
        for c in P["contrasts"]:
            L.append(f"| {c['a']} | {c['b']} | {c['why']} | {fc(c['ratio_en'])} | {fc(c['ratio_nonen'], 3)} | "
                     f"{fc(c['did'])} |")
    for c in P.get("calib_lang_test", []):
        L += ["", f"Calibration-language subset test ({c['a']} / {c['b']} KL ratio in {', '.join(c['calib_langs'])} "
                  f"over the other non-English languages): {fc(c['did'])}"]
    if P.get("decomposition"):
        L += ["", "## RedHat NVFP4: where the divergence comes from (V6)", "",
              "dq: weights dequantized offline with each projection's own scale (weight error only). dqfused: same "
              "with vLLM 0.34.0's fused-layer scale rule. @w4a16: the checkpoint through Marlin (BF16 activations). "
              "Last row: the checkpoint as vLLM runs it (W4A4). KL is not additive; read the ratios as levels.", "",
              "| Variant | KL en | KL non-en | non-en ratio to W4A4 [CI] | en ratio to W4A4 [CI] |", "|---|---:|---:|---:|---:|"]
        for r in P["decomposition"]:
            L.append(f"| {r['variant']} | {f(1000 * r['kl_en'], 1)} | {f(1000 * r['kl_nonen_mean'], 1)} | "
                     f"{fc(r['nonen_ratio_to_w4a4'], 3)} | {fc(r['en_ratio_to_w4a4'], 3)} |")
    tails = {v: r["tail"] for v, r in P["variants"].items() if r.get("tail")}
    if tails:
        L += ["", "## Tail within one prompt kind (Dolly instruct prompts, every language)", "",
              "| Checkpoint | zu / core median | is / core median | zu rank | is rank | zu per entropy | is per entropy |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for v, t in tails.items():
            L.append(f"| {v} | {f(t['zu_over_core'])} | {f(t['is_over_core'])} | {t['zu_rank']} | {t['is_rank']} | "
                     f"{f(t['zu_per_entropy_over_core'])} | {f(t['is_per_entropy_over_core'])} |")
        L.append(f"\nzu and is both in the top 3 of 30 languages: {sum(t['both_top3'] for t in tails.values())} of "
                 f"{len(tails)} checkpoints.")
    for key, title in (("ref_text", "Reference text, BOS-corrected (score_refbos.parquet)"),
                       ("ref_chat", "Reference text in the chat template (score_refchat.parquet)")):
        rt = P.get(key, {})
        if not (rt.get("bf16") or rt.get("variants") or rt.get("decision")):
            continue
        L += ["", f"## {title}", ""]
        dec = rt.get("decision")
        if dec:
            L.append(f"Pre-registered format choice: {dec.get('verdict')}"
                     + (f", format `{dec['format']}`" if dec.get("format") else "")
                     + (f" (rejected on all documents: {', '.join(dec['rejected_on_full_set'])})"
                        if dec.get("rejected_on_full_set") else "") + ".")
            if dec.get("verdict") == "not_measurable":
                L.append("No pre-registered chat-wrapped format passes the validity rule: reference-text ΔNLL and "
                         "Δtop-1 are not measurable for this model.")
            L.append("")
        for v, r in rt["bf16"].items():
            L.append(f"- {v}: NLL {r['nll_per_token']:.3f} nats/token, by document position "
                     f"[{', '.join(f(x) for x in r['by_position'])}] (0-4, 4-16, 16-64, 64+), late/early "
                     f"{f(r['late_over_early'])}, {r['docs']} documents: validity rule "
                     + ("passed" if r["rule_ok"] else "FAILED (" + "; ".join(r["rule_fails"]) + "): not measurable"))
        if rt["variants"]:
            L += ["", "| Checkpoint | vs | ΔNLL en (%) | ΔNLL non-en mean (%) | Δtop-1 non-en mean (pts) |",
                  "|---|---|---:|---:|---:|"]
            for v, r in rt["variants"].items():
                L.append(f"| {v} | {r['ref']} | {f(r['dnll_rel_en'])} | {f(r['dnll_rel_nonen_mean'])} | "
                         f"{f(r['dtop1_nonen_mean'])} |")
        if rt.get("not_measurable"):
            L += ["", "Not measurable: " + ", ".join(sorted(rt["not_measurable"]))]
    if P["skipped"]:
        L += ["", "Skipped: " + "; ".join(f"{k} ({v})" for k, v in P["skipped"].items())]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--ref", help="per-variant tables: the reference variant")
    ap.add_argument("--variants", help="per-variant tables: comma list")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--legacy-ci", action="store_true",
                    help="run 1's analysis exactly (sample-level CIs, run-1 reference text, no LID siblings)")
    ap.add_argument("--ref-text", default="auto", choices=["auto", "refbos", "run1", "none"],
                    help="auto: BOS-corrected scores when both sides have them; never run 1's for "
                         + ",".join(sorted(RUN1_REF_INVALID)))
    ap.add_argument("--pooled", action="store_true", help="pooled statistics for every variant of --base")
    ap.add_argument("--base", help="--pooled: qwen38 or gemma4")
    ap.add_argument("--data", type=Path, default=HERE / "data", help="--pooled: for chat_prompts.jsonl (prompt kinds)")
    ap.add_argument("--groups", action="store_true", help="print 'REF SUFFIX V1,V2,...' table groups of --base")
    a = ap.parse_args()
    if a.groups:
        for r, suf, vs in report_groups(a.results, a.base):
            print(r, suf or "-", ",".join(vs))
        return
    if a.out is None:
        ap.error("--out is required")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.pooled:
        P = pooled(a.results, a.base, a.data, [v for v in (a.variants or "").split(",") if v] or None)
        (a.out / "pooled.json").write_text(json.dumps(jsonable(P), indent=1))
        (a.out / "pooled.md").write_text(render_pooled(P))
        print((a.out / "pooled.md").read_text())
        return
    variants = [v for v in a.variants.split(",") if v]
    if a.legacy_ci:
        per = {v: analyze_legacy(a.results, a.ref, v) for v in variants}
        (a.out / "tables.md").write_text(render_legacy(a.ref, variants, per))
        summ = {v: summarize_variant(per[v]) for v in variants}
        (a.out / "summary.json").write_text(json.dumps(jsonable({"ref": a.ref, "summary": summ, "per_language": per}),
                                                       indent=1))
    else:
        if a.ref_text == "run1":   # explicit request for run-1 reference text (invalid for Gemma; for audits only)
            res = {v: analyze_run1_ref(a.results, a.ref, v) for v in variants}
        else:
            res = {v: analyze(a.results, a.ref, v, a.ref_text) for v in variants}
        per = {v: r[0] for v, r in res.items()}
        metas = {v: r[1] for v, r in res.items()}
        (a.out / "tables.md").write_text(render(a.ref, variants, per, metas))
        summ = {}
        for v in variants:
            s = summarize_variant(per[v])
            sig = fid_significant(per[v])
            s.update({"fid_sig_langs": sig, "ref_text_source": metas[v]["ref_text_source"],
                      "ref_text_reason": metas[v].get("ref_text_reason"),
                      "ref_chat_source": metas[v].get("ref_chat_source"),
                      "ref_chat_reason": metas[v].get("ref_chat_reason")})
            chat = {l: r for l, r in per[v].items() if "dnll_rel_refchat" in r}
            if chat:
                non = [l for l in chat if l != "en"]
                s.update({"dnll_rel_refchat_en": chat.get("en", {}).get("dnll_rel_refchat", (math.nan,))[0],
                          "dnll_rel_refchat_nonen_mean": float(np.mean([chat[l]["dnll_rel_refchat"][0] for l in non]))
                          if non else math.nan,
                          "dtop1_refchat_nonen_mean": float(np.mean([chat[l]["dtop1_refchat"][0] for l in non]))
                          if non else math.nan})
            if metas[v]["reference_row"]:
                s.update({"gap_median": None, "n_lang_gap_ge2_ci": None})
            summ[v] = s
        (a.out / "summary.json").write_text(json.dumps(jsonable(
            {"ref": a.ref, "ci": "prompt-clustered (kl_own, gap); items (accuracy); documents (reference text)",
             "summary": summ, "per_language": per}), indent=1))
    print((a.out / "tables.md").read_text().split("\n## ")[0])


def analyze_run1_ref(results, ref, variant):
    rd, vd = results / ref, results / variant
    langs, meta = analyze(results, ref, variant, "none")
    s = score_metrics_v2(rd, vd, "score.parquet")
    for lang, r in s.items():
        langs.setdefault(lang, {}).update({k: v for k, v in r.items() if k not in ("own_diff", "kl_own")})
    meta["ref_text_source"] = "score.parquet"
    return langs, meta


if __name__ == "__main__":
    main()
