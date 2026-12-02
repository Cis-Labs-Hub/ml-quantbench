"""Recompute and assert the follow-up statistics of ML-QuantBench (KV-cache controls, RedHat NVFP4 decomposition,
chat-wrapped reference text) from a results directory holding run 1 and the follow-up runs (CPU only, about 1 minute).

  python checks_followup.py RESULTS_DIR [--data data] [--print]

RESULTS_DIR is run 1's results_raw/ after run_followup.sh has added its variants (@kvbf16, @w4a16, -dq, -dqfused,
score_refbos/score_refchat files, dequant_report.json, diag_gemma_ref.json, refchat_decision.json). --print lists
every value without asserting. Sections:
  I   integrity: pairing with run 1's BF16 samples, identical reference documents in every run, distinctness of the
      decomposition variants, the dequantization report
  K   pooled KL statistics with the follow-up variants (KV cache, RedHat decomposition, contrasts)
  R   reference text: raw / BOS / chat-wrapped formats, and the token-level pattern behind RedHat NVFP4's negative
      ΔNLL in the wrapper (README.md, Controls)
  S   run-1 accuracy counts as tables.py computes them
Bootstrap (section K): 2,000 prompt-clustered resamples, seed 20261201, restarted for each base model, as in
analyze.py --pooled and tables.py; the section asserts that it equals analyze.pooled() value for value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE
sys.path.insert(0, str(HERE))
from langs import CODES  # noqa: E402
import checks as C  # noqa: E402  (run-1 loaders and bootstrap primitives)

B, SEED = C.B, C.SEED
NON = C.NON
RESULTS = []


def check(name, value, expect=None, tol=None):
    """Record a value; expect/tol as published (tol None = exact)."""
    RESULTS.append((name, value, expect, tol))


def q(x, nd):
    """tolerance for a number quoted with nd decimals."""
    return 0.5 * 10 ** (-nd) + 1e-9


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def toks(df, ids):
    """concatenated per-token log-probs, top-1 flags and document positions of the rows ids (in order)."""
    sub = df.loc[ids]
    lp = [np.asarray(x, float) for x in sub.logprobs]
    t1 = [np.asarray(x, bool) for x in sub.top1]
    pos = [np.arange(len(x)) for x in lp]
    return np.concatenate(lp), np.concatenate(t1), np.concatenate(pos)


def read(results, v, f="score.parquet", st=None):
    s = pd.read_parquet(results / v / f)
    if st:
        s = s[s.set == st]
    return s.set_index("id")


# ======================================================================================== I. integrity and audit
FU_OWN = {"qwen38": ["qwen38-radixark-nvfp4@kvbf16", "qwen38-unsloth-nvfp4@kvbf16"],
          "gemma4": ["gemma4-nvidia-nvfp4@kvbf16", "gemma4-redhat-nvfp4@w4a16", "gemma4-redhat-nvfp4-dq",
                     "gemma4-redhat-nvfp4-dqfused"]}
G_REF = ["gemma4-bf16", "gemma4-gguf-bf16", "gemma4-nvidia-nvfp4", "gemma4-cyankiwi-awq", "gemma4-redhat-nvfp4",
         "gemma4-redhat-fp8", "gemma4-unsloth-udq4km", "gemma4-unsloth-udq4kxl"]
G_DQ = ["gemma4-redhat-nvfp4-dq", "gemma4-redhat-nvfp4-dqfused"]


def sec_integrity(M: Path):
    # I.5 pairing: every follow-up own-sample unit scored exactly the BF16 samples of run 1 (same ids, same lengths)
    for b, vs in FU_OWN.items():
        ref = read(M, f"{b}-bf16", st="own")
        good = 0
        for v in vs:
            s = read(M, v, st="own")
            good += (len(s) == 1500 and set(s.index) == set(ref.index)
                     and (s.loc[ref.index].logprobs.map(len).values == ref.logprobs.map(len).values).all())
        check(f"I.own_pairing_exact.{b}", good, len(vs), None)
        shas = {json.loads((M / v / "meta.json").read_text()).get("own_samples_sha1") for v in vs}
        check(f"I.own_samples_sha1_distinct_values.{b}", len(shas), 1, None)
    # I.6 reference documents: identical documents and lengths in every Gemma run; wrapped = run-1 raw length + 1
    raw = read(M, "gemma4-bf16", st="ref")
    for f, vs in (("score_refchat.parquet", G_REF + G_DQ), ("score_refbos.parquet", G_REF)):
        good = 0
        for v in vs:
            s = read(M, v, f)
            lens = s.logprobs.map(len)
            good += (len(s) == 1800 and set(s.index) == set(raw.index)
                     and (lens.loc[raw.index].values == raw.logprobs.map(len).values + 1).all()
                     and not any(np.isnan(np.asarray(x, float)).any() for x in s.logprobs))
        check(f"I.ref_docs_aligned.{f.split('.')[0]}", good, len(vs), None)
    # I.7 the V6 variants are four different models, not one model scored several times
    rh = ["gemma4-redhat-nvfp4", "gemma4-redhat-nvfp4@w4a16", "gemma4-redhat-nvfp4-dq", "gemma4-redhat-nvfp4-dqfused"]
    check("I.v6_score_files_distinct_sha256", len({sha(M / v / "score.parquet") for v in rh}), 4, None)
    bf = read(M, "gemma4-bf16", st="own")
    T = {v: toks(read(M, v, st="own"), bf.index) for v in rh + ["gemma4-bf16", "gemma4-gguf-bf16"]}
    S = {v: read(M, v, st="own").loc[bf.index].logprobs for v in rh}
    same = sum(np.array_equal(np.asarray(a), np.asarray(c)) for i, x in enumerate(rh) for y in rh[i + 1:]
               for a, c in zip(S[x], S[y]))
    check("I.v6_identical_sequences_any_pair", int(same), 0, None)
    rms = lambda a, c: float(np.sqrt(np.mean((T[a][0] - T[c][0]) ** 2)))
    check("I.rms_tok.dq_vs_dqfused", rms("gemma4-redhat-nvfp4-dq", "gemma4-redhat-nvfp4-dqfused"), 0.088, q(0, 3))
    check("I.rms_tok.w4a16_vs_dqfused", rms("gemma4-redhat-nvfp4@w4a16", "gemma4-redhat-nvfp4-dqfused"), 0.112, q(0, 3))
    check("I.rms_tok.engine_control_bf16", rms("gemma4-bf16", "gemma4-gguf-bf16"), 0.081, q(0, 3))
    check("I.rms_tok.bf16_vs_dq", rms("gemma4-bf16", "gemma4-redhat-nvfp4-dq"), 0.663, q(0, 3))
    check("I.rms_tok.w4a4_vs_w4a16", rms("gemma4-redhat-nvfp4", "gemma4-redhat-nvfp4@w4a16"), 0.639, q(0, 3))
    d = T["gemma4-redhat-nvfp4-dq"][0] - T["gemma4-redhat-nvfp4-dqfused"][0]
    check("I.share_tokens_equal.dq_vs_dqfused", float((d == 0).mean()), 0.22, q(0, 2))
    # I.8 the dequantization report
    R = json.loads((M / "dequant_report.json").read_text())
    fs, ins = R["fused_scale_mismatch"], R["input_scale_mismatch"]
    check("I.dq.quantized_modules", R["quantized_modules"], 11725, None)
    check("I.dq.qkv_groups_mismatched", fs["qkv_proj"]["mismatched"], 5, None)
    check("I.dq.qkv_min_ratio", fs["qkv_proj"]["min_ratio"], 0.568, q(0, 3))
    check("I.dq.gate_up_mismatched", fs["gate_up_proj"]["mismatched"] + fs["experts.w13"]["mismatched"], 0, None)
    check("I.dq.expert_groups", fs["experts.w13"]["groups"], 3840, None)
    check("I.dq.input_scale_mismatched", sum(x["mismatched"] for x in ins.values()), 0, None)
    check("I.dq.unquantized_identical", R["unquantized_tensors_vs_bf16"]["identical"], 748, None)
    check("I.dq.unquantized_different", R["unquantized_tensors_vs_bf16"]["different"], 0, None)
    check("I.dq.ct_vs_local_max_rel_diff", R["ct_vs_local_max_rel_diff"], 0.0, None)
    check("I.dq.gate_up_order_err", R["expert_gate_up_order"]["err_gate_up"], 0.095, q(0, 3))
    check("I.dq.gate_up_swapped_err", R["expert_gate_up_order"]["err_up_gate"], 1.41, q(0, 2))
    re_dq, re_f = R["rel_err_vs_bf16"]["gemma4-redhat-nvfp4-dq"], R["rel_err_vs_bf16"]["gemma4-redhat-nvfp4-dqfused"]
    med = [x["median"] for x in re_dq.values()]
    check("I.dq.rel_err_median_min", min(med), 0.094, q(0, 3))
    check("I.dq.rel_err_median_max", max(med), 0.095, q(0, 3))
    check("I.dq.rel_err_max_any_module", max(x["max"] for x in re_dq.values()), 0.095, q(0, 3))
    check("I.dqfused.q_proj_max_rel_err", re_f["q_proj"]["max"], 0.438, q(0, 3))
    check("I.dqfused.other_modules_equal_dq", sum(re_f[k] == re_dq[k] for k in re_dq if k != "q_proj"), 8, None)


# ================================================================================================ K. pooled KL
FU_KL = {"qwen38": ["qwen38-radixark-nvfp4@kvbf16", "qwen38-unsloth-nvfp4@kvbf16"],
         "gemma4": ["gemma4-nvidia-nvfp4@kvbf16", "gemma4-redhat-nvfp4@w4a16", "gemma4-redhat-nvfp4-dq",
                    "gemma4-redhat-nvfp4-dqfused"]}


def kl_all(M: Path):
    """K[v] = (B+1, 30) per-language KL for every run-1 quantized checkpoint, engine control and follow-up variant,
    with resamples restarted per base model (= analyze.pooled)."""
    S = C.load_seq(M, run1_only=False)
    REF_OF = dict(C.REF_OF)
    for b, vs in FU_KL.items():
        for v in vs:
            REF_OF[v] = C.REFS[b]
    K = {}
    for b in C.REFS:
        w = C.own_weights(S, C.REFS[b], np.random.default_rng(SEED))
        for v in C.VLLM_Q[b] + C.GGUF_Q[b] + [f"{b}-gguf-bf16"] + FU_KL[b]:
            ref = REF_OF[v]
            Mx = np.zeros((B + 1, 30))
            for j, (ids, W) in enumerate(w):
                dd = S[ref].loc[ids].slp.values - S[v].loc[ids].slp.values
                nn = S[ref].loc[ids].n.values.astype(float)
                Mx[:, j] = (W @ dd) / (W @ nn)
            K[v] = Mx
    return S, K


def ci3(x):
    return float(x[0]), *map(float, np.percentile(x[1:], [2.5, 97.5]))


def chk_ci(name, x, exp, nd):
    p, lo, hi = ci3(x)
    check(name, p, exp[0], q(0, nd)); check(name + "_lo", lo, exp[1], q(0, nd)); check(name + "_hi", hi, exp[2], q(0, nd))


def nonen(Mx):
    return Mx[:, NON].mean(1)


def sec_pooled(M: Path, data: Path):
    S, K = kl_all(M)
    k = lambda v: nonen(K[v]) * 1000
    e = lambda v: K[v][:, 0] * 1000
    # levels (mnat/token) of the follow-up variants
    for v, en, non in (("qwen38-radixark-nvfp4@kvbf16", 28.7, (48.7, 47.3, 50.1)),
                       ("qwen38-unsloth-nvfp4@kvbf16", 19.3, (25.5, 24.5, 26.4)),
                       ("gemma4-nvidia-nvfp4@kvbf16", 48.2, (72.7, 69.7, 75.3)),
                       ("gemma4-redhat-nvfp4@w4a16", 105.3, (130.5, None, None)),
                       ("gemma4-redhat-nvfp4-dq", 106.2, (130.4, None, None)),
                       ("gemma4-redhat-nvfp4-dqfused", 105.9, (130.4, None, None))):
        check(f"K.kl_en.{v}", float(e(v)[0]), en, q(0, 1))
        if non[1] is None:
            check(f"K.kl_nonen.{v}", float(k(v)[0]), non[0], q(0, 1))
        else:
            chk_ci(f"K.kl_nonen.{v}", k(v), non, 1)
    # Gemma run-1 levels under the per-base resamples (public tables): RELEASE_STAGING discrepancy (e)
    chk_ci("K.kl_nonen.gemma4-cyankiwi-awq", k("gemma4-cyankiwi-awq"), (82.7, 79.7, 85.4), 1)
    chk_ci("K.kl_nonen.gemma4-redhat-nvfp4", k("gemma4-redhat-nvfp4"), (221.2, 214.9, 226.2), 1)
    chk_ci("K.kl_nonen.gemma4-nvidia-nvfp4", k("gemma4-nvidia-nvfp4"), (79.1, 76.0, 81.8), 1)
    chk_ci("K.kl_nonen.gemma4-redhat-fp8", k("gemma4-redhat-fp8"), (20.1, 19.1, 20.9), 1)
    chk_ci("K.kl_nonen.gemma4-unsloth-udq4km", k("gemma4-unsloth-udq4km"), (19.7, 18.7, 20.6), 1)
    chk_ci("K.kl_nonen.gemma4-unsloth-udq4kxl", k("gemma4-unsloth-udq4kxl"), (19.3, 18.3, 20.2), 1)
    # ratios (non-English, English) and difference in differences
    def ratio(a, b_, tag, non=None, en=None, did=None, nd=(3, 2, 2)):
        if non:
            chk_ci(f"K.{tag}.ratio_nonen", nonen(K[a]) / nonen(K[b_]), non, nd[0])
        if en:
            chk_ci(f"K.{tag}.ratio_en", K[a][:, 0] / K[b_][:, 0], en, nd[1])
        if did:
            chk_ci(f"K.{tag}.did", C.geo_gap(K[a]) / C.geo_gap(K[b_]), did, nd[2])
    # KV cache: FP8 (as declared) over BF16, same checkpoint
    ratio("qwen38-radixark-nvfp4", "qwen38-radixark-nvfp4@kvbf16", "kv.radixark", (1.019, 1.002, 1.039),
          (1.09, 0.96, 1.25), (0.93, 0.81, 1.06))
    ratio("qwen38-unsloth-nvfp4", "qwen38-unsloth-nvfp4@kvbf16", "kv.unsloth", (1.027, 1.000, 1.053),
          (0.93, 0.77, 1.11), (1.11, 0.92, 1.34))
    ratio("gemma4-nvidia-nvfp4", "gemma4-nvidia-nvfp4@kvbf16", "kv.nvidia_gemma", (1.089, 1.068, 1.110),
          (1.12, 1.02, 1.22), (0.99, 0.90, 1.08))
    # pre-registered calibration contrasts: as served (run 1) and with both sides on a BF16 KV cache
    ratio("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4", "cal.gemma", (2.795, 2.729, 2.867), (3.26, 2.90, 3.65),
          (0.90, 0.80, 1.01))
    ratio("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4@kvbf16", "cal.gemma_kvbf16", (3.043, 2.964, 3.129),
          (3.64, 3.16, 4.20), (0.88, 0.76, 1.02))
    ratio("qwen38-radixark-nvfp4", "qwen38-nvidia-nvfp4", "cal.qwen", (1.182, 1.154, 1.211), (1.20, 1.02, 1.45),
          (0.98, 0.82, 1.17))
    ratio("qwen38-radixark-nvfp4@kvbf16", "qwen38-nvidia-nvfp4", "cal.qwen_kvbf16", (1.160, 1.131, 1.188),
          (1.11, 0.90, 1.38), (1.05, 0.85, 1.29))
    ratio("qwen38-unsloth-nvfp4@kvbf16", "qwen38-nvidia-nvfp4", "unsloth_vs_nvidia_kvbf16", (0.606, 0.585, 0.628),
          (0.75, 0.60, 0.92), (0.83, 0.67, 1.04))
    ratio("gemma4-unsloth-udq4km", "gemma4-nvidia-nvfp4", "gemma_udq4km_vs_nvidia", None, None, (1.30, 1.01, 1.76))
    idx = {l: i for i, l in enumerate(CODES)}
    cal = [idx[l] for l in ("de", "es", "fr", "ja", "zh")]
    oth = [i for l, i in idx.items() if l != "en" and i not in cal]
    for a, tag, exp in (("qwen38-radixark-nvfp4", "as_served", (0.96, 0.91, 1.03)),
                        ("qwen38-radixark-nvfp4@kvbf16", "kvbf16", (1.00, 0.93, 1.06))):
        r = K[a] / K["qwen38-nvidia-nvfp4"]
        gm = lambda cols: np.exp(np.log(np.clip(r[:, cols], 1e-12, None)).mean(1))
        chk_ci(f"K.cal.qwen_calib_langs.{tag}", gm(cal) / gm(oth), exp, 2)
    # NVFP4 spread on Qwen at equal (BF16) KV cache
    check("K.qwen_nvfp4_range_kvbf16", float(k("qwen38-radixark-nvfp4@kvbf16")[0] / k("qwen38-unsloth-nvfp4@kvbf16")[0]),
          1.91, q(0, 2))
    check("K.qwen_nvfp4_range_as_served", float(k("qwen38-radixark-nvfp4")[0] / k("qwen38-unsloth-nvfp4")[0]),
          1.90, q(0, 2))
    # RedHat NVFP4 decomposition (V6)
    W = "gemma4-redhat-nvfp4"
    for v, nonr, enr in (("gemma4-redhat-nvfp4-dq", (0.590, 0.582, 0.598), (0.606, 0.577, 0.632)),
                         ("gemma4-redhat-nvfp4@w4a16", (0.590, 0.582, 0.598), (0.601, 0.571, 0.628))):
        chk_ci(f"K.v6.{v}_over_w4a4.nonen", nonen(K[v]) / nonen(K[W]), nonr, 3)
        chk_ci(f"K.v6.{v}_over_w4a4.en", K[v][:, 0] / K[W][:, 0], enr, 3)
    ratio(W, "gemma4-redhat-nvfp4@w4a16", "v6.activation", (1.695, 1.672, 1.717), (1.66, 1.59, 1.75),
          (1.01, 0.96, 1.06))
    ratio("gemma4-redhat-nvfp4@w4a16", "gemma4-redhat-nvfp4-dqfused", "v6.marlin_vs_offline", (1.000, 0.997, 1.003),
          (0.99, 0.98, 1.01), (1.01, 1.00, 1.02))
    ratio("gemma4-redhat-nvfp4-dqfused", "gemma4-redhat-nvfp4-dq", "v6.fused_scale_rule", (1.000, 0.998, 1.002),
          (1.00, 0.99, 1.01), (1.00, 0.99, 1.01))
    ratio("gemma4-redhat-nvfp4-dq", "gemma4-nvidia-nvfp4@kvbf16", "v6.redhat_weights_vs_nvidia_total",
          (1.795, 1.752, 1.842), (2.21, 1.92, 2.57), (0.86, 0.74, 1.00))
    ratio("gemma4-redhat-nvfp4-dq", "gemma4-unsloth-udq4kxl", "v6.redhat_weights_vs_udq4kxl", (6.76, 6.49, 7.07),
          None, None, nd=(2, 2, 2))
    # F1 at equal KV cache: the two FP8-KV checkpoints of the F1 table, re-expressed against UD-Q4_K_XL
    ratio("gemma4-nvidia-nvfp4@kvbf16", "gemma4-unsloth-udq4kxl", "f1.nvidia_gemma_kvbf16_vs_udq4kxl",
          (3.76, 3.60, 3.93), None, None, nd=(2, 2, 2))
    ratio("qwen38-unsloth-nvfp4@kvbf16", "qwen38-unsloth-udq4kxl", "f1.unsloth_qwen_kvbf16_vs_udq4kxl",
          (4.44, 4.13, 4.78), None, None, nd=(2, 2, 2))
    check("K.f1.min_cyankiwi_qwen", float(k("qwen38-cyankiwi-awq")[0] / k("qwen38-unsloth-udq4kxl")[0]), 3.66, q(0, 2))
    check("K.f1.max_redhat_gemma", float(k("gemma4-redhat-nvfp4")[0] / k("gemma4-unsloth-udq4kxl")[0]), 11.45, q(0, 2))
    # tail on instruct prompts for the BF16-KV nvidia-Gemma (F4)
    kinds = {json.loads(l)["id"]: json.loads(l)["kind"] for l in (data / "chat_prompts.jsonl").open(encoding="utf-8")}
    for v, zu, is_ in (("gemma4-nvidia-nvfp4@kvbf16", 2.87, 3.53), ("gemma4-nvidia-nvfp4", 2.67, 2.99)):
        ref = S["gemma4-bf16"]
        o = ref[ref.set == "own"].copy()
        o["kind"] = [kinds[i.rsplit("#", 1)[0]] for i in o.index]
        o["d"] = o.slp - S[v].loc[o.index].slp
        a = o[o.kind == "instruct"].groupby("lang")[["d", "n"]].sum()
        kl = a.d / a.n
        med = np.median(kl[C.CORE])
        check(f"K.tail.zu_over_core.{v}", float(kl["zu"] / med), zu, q(0, 2))
        check(f"K.tail.is_over_core.{v}", float(kl["is"] / med), is_, q(0, 2))
    # the implementation above equals analyze.pooled (the code the public tables run)
    import analyze as A
    dev = 0.0
    for b in ("qwen38", "gemma4"):
        P = A.pooled(M, b, data)
        for v, r in P["variants"].items():
            if v in K:
                dev = max(dev, abs(r["kl_nonen_mean_ci"][1] - float(np.percentile(nonen(K[v])[1:], 2.5))),
                          abs(r["kl_en"] - K[v][0, 0]))
        for c in P["contrasts"]:
            x = C.geo_gap(K[c["a"]]) / C.geo_gap(K[c["b"]])
            dev = max(dev, abs(c["did"][2] - float(np.percentile(x[1:], 97.5))))
    check("K.max_abs_dev_vs_analyze_pooled", dev, 0.0, 1e-12)
    return S, K


# ============================================================================================= R. reference text
def sec_reftext(M: Path, K):
    # BF16 NLL per format (nats/token), both engines
    def nll(v, f):
        s = read(M, v, f, st="ref")
        lp = np.concatenate([np.asarray(x, float) for x in s.logprobs])
        return float(-np.nanmean(lp)), float(-np.nansum(lp) / s.chars.sum())
    check("R.nll.gemma_raw", nll("gemma4-bf16", "score.parquet")[0], 6.906, q(0, 3))
    check("R.nll.gemma_bos", nll("gemma4-bf16", "score_refbos.parquet")[0], 10.429, q(0, 3))
    check("R.nll.gemma_bos_gguf", nll("gemma4-gguf-bf16", "score_refbos.parquet")[0], 10.400, q(0, 3))
    check("R.nll.gemma_wrapped", nll("gemma4-bf16", "score_refchat.parquet")[0], 3.735, q(0, 3))
    check("R.nll.gemma_wrapped_gguf", nll("gemma4-gguf-bf16", "score_refchat.parquet")[0], 3.737, q(0, 3))
    check("R.nll.qwen_raw", nll("qwen38-bf16", "score.parquet")[0], 2.309, q(0, 3))
    gw, qr = nll("gemma4-bf16", "score_refchat.parquet")[1], nll("qwen38-bf16", "score.parquet")[1]
    check("R.nats_per_char.gemma_wrapped", gw, 1.158, q(0, 3))
    check("R.nats_per_char.qwen_raw", qr, 0.807, q(0, 3))
    check("R.nats_per_char.gemma_raw", nll("gemma4-bf16", "score.parquet")[1], 2.131, q(0, 3))
    check("R.nats_per_char.ratio_gemma_wrapped_over_qwen", gw / qr, 1.43, q(0, 2))
    for v, x in (("gemma4-bf16", 0.212), ("qwen38-bf16", 0.808)):
        s = read(M, v, st="own")
        check(f"R.own_sample_nll.{v}", float(-np.concatenate([np.asarray(z, float) for z in s.logprobs]).mean()), x,
              q(0, 3))
    # the pre-registered decision and the diagnostic
    D = json.loads((M / "refchat_decision.json").read_text())
    check("R.decision_confirmed_reply_empty", int(D["verdict"] == "confirmed" and D["format"] == "reply_empty"), 1, None)
    check("R.decision_rejected_on_full_set", len(D["rejected_on_full_set"]), 0, None)
    check("R.wrapped_late_over_early", D["bf16_full_set"]["late_over_early"], 0.61, q(0, 2))
    for i, x in enumerate((9.43, 5.71, 4.33, 3.24)):
        check(f"R.wrapped_bucket_{i}", D["bf16_full_set"]["buckets"][i]["nll"], x, q(0, 2))
    G = json.loads((M / "diag_gemma_ref.json").read_text())["formats"]
    for f, x in (("raw", 8.147), ("bos", 9.978), ("reply", 4.778), ("reply_empty", 4.493), ("quoted", 12.125),
                 ("reply_hist", 10.868)):
        check(f"R.diag60.nll.{f}", G[f]["nll"], x, q(0, 3))
    check("R.diag60.passing", int(json.loads((M / "diag_gemma_ref.json").read_text())["passing"] == ["reply_empty"]), 1,
          None)
    check("R.diag60.max_ctrl_mass_any_format", max(G[f]["ctrl_mass_mean"] for f in G), 0.016, q(0, 3))
    check("R.diag60.max_argmax_ctrl_share_any_format", max(G[f]["argmax_ctrl_share"] for f in G), 0.018, q(0, 3))
    check("R.diag60.raw_nll_minus_renormalized_ordinary", G["raw"]["nll"] - G["raw"]["nll_renorm_ordinary"], 0.002,
          q(0, 3))
    # per-checkpoint ΔNLL (%) and Δtop-1 (pts) in the wrapper: mean over 29 languages (as analyze.ref_text_pooled)
    bf = read(M, "gemma4-bf16", "score_refchat.parquet")
    gg = read(M, "gemma4-gguf-bf16", "score_refchat.parquet")
    def seq(df):
        return pd.DataFrame({"lang": df.lang, "slp": [float(np.sum(x)) for x in df.logprobs],
                             "n": [len(x) for x in df.logprobs], "t1": [int(np.sum(x)) for x in df.top1]}, index=df.index)
    SB, SG = seq(bf), seq(gg)
    exp = {"gemma4-cyankiwi-awq": (0.96, -0.41, 1.23), "gemma4-nvidia-nvfp4": (0.10, -0.34, 0.41),
           "gemma4-redhat-fp8": (0.07, -0.04, -0.26), "gemma4-redhat-nvfp4": (-2.66, -1.00, -0.99),
           "gemma4-redhat-nvfp4-dq": (-2.15, -0.50, -0.81), "gemma4-redhat-nvfp4-dqfused": (-2.23, -0.46, -0.86),
           "gemma4-unsloth-udq4km": (0.06, -0.03, 0.45), "gemma4-unsloth-udq4kxl": (0.04, -0.03, 0.47),
           "gemma4-gguf-bf16": (0.06, -0.03, 0.00)}
    out = {}
    for v, (dn, dt, den) in exp.items():
        R0 = SG if v.startswith("gemma4-unsloth") else SB
        V = seq(read(M, v, "score_refchat.parquet")).loc[R0.index]
        g = pd.DataFrame({"lang": R0.lang, "d": R0.slp - V.slp, "nll": -R0.slp, "h": V.t1 - R0.t1, "n": R0.n})
        a = g.groupby("lang")[["d", "nll", "h", "n"]].sum()
        rel, top = 100 * a.d / a.nll, 100 * a.h / a.n
        nonl = [l for l in a.index if l != "en"]
        out[v] = (float(rel[nonl].mean()), float(top[nonl].mean()))
        check(f"R.wrapped.dnll_rel_nonen.{v}", out[v][0], dn, q(0, 2))
        check(f"R.wrapped.dtop1_nonen.{v}", out[v][1], dt, q(0, 2))
        check(f"R.wrapped.dnll_rel_en.{v}", float(rel["en"]), den, q(0, 2))
    six = ["gemma4-cyankiwi-awq", "gemma4-nvidia-nvfp4", "gemma4-redhat-fp8", "gemma4-redhat-nvfp4",
           "gemma4-unsloth-udq4km", "gemma4-unsloth-udq4kxl"]
    kl = [float(nonen(K[v])[0]) for v in six]
    check("R.wrapped.spearman_kl_vs_dtop1.six_checkpoints", C.spearman(kl, [out[v][1] for v in six]), -0.94, q(0, 2))
    check("R.wrapped.spearman_kl_vs_dnll.six_checkpoints", C.spearman(kl, [out[v][0] for v in six]), 0.14, q(0, 2))
    check("R.wrapped.max_abs_dnll_rel_nonen", max(abs(out[v][0]) for v in six), 2.66, q(0, 2))
    # why RedHat NVFP4 lowers the NLL: the token mix of the probe, by the BF16 probability of the actual token
    edges = [-np.inf, np.log(1e-4), np.log(1e-2), np.log(0.1), np.log(0.5), np.log(0.9), 0.01]
    for f, st, tag in (("score_refchat.parquet", "ref", "wrapped"), ("score.parquet", "own", "own")):
        b = read(M, "gemma4-bf16", f, st)
        lb, tb, pos = toks(b, b.index)
        check(f"R.mech.{tag}.share_bf16_p_below_1e-3", float((lb < np.log(1e-3)).mean()),
              {"wrapped": 0.22, "own": 0.001}[tag], q(0, {"wrapped": 2, "own": 3}[tag]))
        check(f"R.mech.{tag}.bf16_top1", float(tb.mean()), {"wrapped": 0.45, "own": 0.92}[tag], q(0, 2))
        lq, tq, _ = toks(read(M, "gemma4-redhat-nvfp4", f, st), b.index)
        d = lq - lb                                    # > 0: RedHat gives the actual token more probability
        g = pd.Series(d).groupby(pd.cut(lb, edges), observed=False).mean().values
        if tag == "wrapped":
            check("R.mech.wrapped.redhat_gain_bf16_p_below_1e-4", float(g[0]), 1.17, q(0, 2))
            check("R.mech.wrapped.redhat_gain_bf16_p_1e-4_to_1e-2", float(g[1]), 0.32, q(0, 2))
            check("R.mech.wrapped.redhat_gain_bf16_p_0.1_to_0.9_min", float(min(g[3], g[4])), -0.34, q(0, 2))
            check("R.mech.wrapped.redhat_gain_when_bf16_top1_right", float(d[tb].mean()), -0.18, q(0, 2))
            check("R.mech.wrapped.redhat_gain_when_bf16_top1_wrong", float(d[~tb].mean()), 0.32, q(0, 2))
            check("R.mech.wrapped.share_bf16_p_below_1e-4", float((lb < np.log(1e-4)).mean()), 0.134, q(0, 3))
            pb = pd.Series(-d).groupby(pd.cut(pos, [-1, 3, 15, 63, 10 ** 6]), observed=False).mean().values
            check("R.mech.wrapped.redhat_dnll_pos_0_4", float(pb[0]), -0.06, q(0, 2))
            check("R.mech.wrapped.redhat_dnll_pos_4_16", float(pb[1]), -0.23, q(0, 2))
            check("R.mech.wrapped.redhat_dnll_pos_64_plus", float(pb[3]), -0.07, q(0, 2))
            check("R.mech.wrapped.redhat_dnll_negative_all_buckets", int((pb < 0).all()), 1, None)
            lc, _, _ = toks(read(M, "gemma4-cyankiwi-awq", f, st), b.index)
            pc = pd.Series(lb - lc).groupby(pd.cut(pos, [-1, 3, 15, 63, 10 ** 6]), observed=False).mean().values
            check("R.mech.wrapped.cyankiwi_dnll_pos_0_4", float(pc[0]), 0.40, q(0, 2))
            check("R.mech.wrapped.cyankiwi_dnll_pos_4_plus_max", float(max(pc[1:])), 0.034, q(0, 3))
        else:
            check("R.mech.own.redhat_gain_bf16_p_below_1e-4", float(g[0]), 0.59, q(0, 2))
            check("R.mech.own.redhat_gain_bf16_p_0.1_to_0.9_min", float(min(g[3], g[4])), -0.75, q(0, 2))
            check("R.mech.own.redhat_dnll_per_token", float(-d.mean()), 0.214, q(0, 3))
    # Qwen raw (a probe its BF16 model fits: 2.31 nats/token): every quant has a positive ΔNLL, ordered like KL
    b = read(M, "qwen38-bf16", st="ref")
    lb, tb, _ = toks(b, b.index)
    check("R.qwen_raw.share_bf16_p_below_1e-3", float((lb[np.isfinite(lb)] < np.log(1e-3)).mean()), 0.072, q(0, 3))
    qv = ["qwen38-fp8", "qwen38-unsloth-nvfp4", "qwen38-cyankiwi-awq", "qwen38-radixark-nvfp4", "qwen38-nvidia-nvfp4"]
    dn = []
    for v in qv:
        lq, _, _ = toks(read(M, v, st="ref"), b.index)
        ok = np.isfinite(lq) & np.isfinite(lb)
        dn.append(float(-(lq[ok] - lb[ok]).mean()))
    check("R.qwen_raw.positive_dnll_count", sum(x > 0 for x in dn), 5, None)
    check("R.qwen_raw.spearman_kl_vs_dnll", C.spearman([float(nonen(K[v])[0]) for v in qv], dn), 1.0, 1e-9)


# ============================================================== S. run-1 numbers as the public tables compute them
def sec_public(M: Path):
    import analyze as A
    rows = []
    for ref, vs in (("qwen38-bf16", C.VLLM_Q["qwen38"] + ["qwen38-gguf-bf16"]), ("qwen38-gguf-bf16", C.GGUF_Q["qwen38"]),
                    ("gemma4-bf16", C.VLLM_Q["gemma4"] + ["gemma4-gguf-bf16"]),
                    ("gemma4-gguf-bf16", C.GGUF_Q["gemma4"])):
        for v in vs:
            langs, _ = A.analyze(M, ref, v, "none")
            for lang, r in langs.items():
                for b in C.BENCHES:
                    if f"d_{b}" in r:
                        d, lo, hi = r[f"d_{b}"]
                        rows.append(dict(v=v, lang=lang, bench=b, d=d, lo=lo, hi=hi))
    T = pd.DataFrame(rows)
    Q, ctl = T[T.v.isin(C.QUANT)], T[T.v.str.endswith("gguf-bf16")]
    check("S.cells", len(Q), 1001, None)
    check("S.sig_drops", int((Q.hi < 0).sum()), 55, None)
    check("S.sig_gains", int((Q.lo > 0).sum()), 10, None)
    check("S.control_sig_drops", int((ctl.hi < 0).sum()), 3, None)
    check("S.control_sig_gains", int((ctl.lo > 0).sum()), 1, None)
    for v, n in (("qwen38-unsloth-nvfp4", 7), ("gemma4-redhat-nvfp4", 18)):
        check(f"S.sig_drops.{v}", int((Q[Q.v == v].hi < 0).sum()), n, None)
    check("S.mean_dacc.gemma4-redhat-nvfp4", float(Q[Q.v == "gemma4-redhat-nvfp4"].d.mean()), -1.92, q(0, 2))
    # the two cells whose significance depends on the bootstrap stream sit on an upper bound of exactly 0
    a = Q[(Q.v == "qwen38-unsloth-nvfp4") & (Q.lang == "ta") & (Q.bench == "include")].hi.iloc[0]
    b = Q[(Q.v == "gemma4-redhat-nvfp4") & (Q.lang == "ur") & (Q.bench == "include")].hi.iloc[0]
    check("S.boundary_cell.qwen_unsloth_ta_include_hi", float(a), 0.0, 1e-9)
    check("S.boundary_cell.gemma_redhat_ur_include_hi", float(b), -0.4, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("merged", nargs="?", type=Path, default=HERE / "results_raw")
    ap.add_argument("--data", type=Path, default=EXP / "data")
    ap.add_argument("--print", action="store_true", help="print every value, assert nothing")
    a = ap.parse_args()
    C.load_seq(a.merged)          # sets the results directory for checks.py's helpers
    sec_integrity(a.merged)
    S, K = sec_pooled(a.merged, a.data)
    sec_reftext(a.merged, K)
    sec_public(a.merged)
    bad = 0
    for name, val, exp, tol in RESULTS:
        shown = f"{val:.4f}" if isinstance(val, float) else str(val)
        if a.print or exp is None:
            print(f"{name:70s} {shown}")
            continue
        ok = (val == exp) if tol is None else abs(val - exp) <= tol
        if not ok:
            bad += 1
            print(f"FAIL {name}: got {shown}, expected {exp} +- {tol}")
    if not a.print:
        n = sum(1 for r in RESULTS if r[2] is not None)
        print(f"[checks_followup] {n - bad}/{n} asserted values match")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
