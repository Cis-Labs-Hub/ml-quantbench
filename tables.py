"""Derived tables of ML-QuantBench, computed from a results directory with analyze.py's functions (prompt-clustered
CIs; reference text only where its BF16 reference passes the validity rule, README.md, Controls). Run it on run 1's results, or on run 1 merged with the follow-up
control run; tables, README blocks and the Hugging Face dataset files follow whatever variants the directory holds.

  python tables.py --results results_raw [--data data] [--log qb.log] [--readme README.md] [--hf hf_dataset]
  python tables.py --check                      # README.md blocks equal results/readme_tables.md (no results needed)

Writes
  results/bpw.json                   bits per weight per checkpoint, parsed from the run log (only with --log)
  results/tables/checkpoints.csv     one row per scored variant: identity, pooled KL, gaps, accuracy summary
  results/tables/per_language.csv    one row per variant and language: KL, gap, reference text, accuracy, flips
  results/tables/contrasts.csv       paired difference-in-differences contrasts and the calibration-language test
  results/tables/tail.csv            Zulu and Icelandic on instruct prompts (the prompt kind every language has)
  results/tables/decomposition.csv   RedHat NVFP4 decomposition (only when the follow-up variants are present)
  results/readme_tables.md           the generated README blocks
  --readme FILE                      rewrites the <!-- BEGIN GENERATED: x --> ... <!-- END GENERATED: x --> blocks
  --hf DIR                           Hugging Face dataset files (tables as Parquet, per-item scores, chat prompts).
                                     Item texts and answer keys of the evaluation sets are not exported.

KL values in the README are in millinats per token (mnat). "Major languages" are the 19 non-English ML-SpecBench
languages; the major-language gap is the median over them of KL(lang) / KL(en) without translation prompts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import variants as VS  # noqa: E402
from langs import CODES, INFO  # noqa: E402

BASES = ("qwen38", "gemma4")
BENCHES = A.BENCHES
CORE = CODES[1:20]
# As documented by each checkpoint's publisher (model card, recipe or quantization config at the pinned revision).
CHECKPOINT_INFO = {
    "qwen38-fp8": ("FP8 block", "none"),
    "qwen38-unsloth-nvfp4": ("NVFP4, FP8 KV", "not documented"),
    "qwen38-cyankiwi-awq": ("AWQ INT4 (W4A16)", "not documented"),
    "qwen38-radixark-nvfp4": ("NVFP4 MLP, FP8 attention, FP8 KV", "English (cnn_dailymail)"),
    "qwen38-nvidia-nvfp4": ("NVFP4 MLP, FP8 attention", "about 14% multilingual"),
    "qwen38-unsloth-udq4km": ("GGUF UD-Q4_K_M", "importance matrix"),
    "qwen38-unsloth-udq4kxl": ("GGUF UD-Q4_K_XL", "importance matrix"),
    "gemma4-nvidia-nvfp4": ("NVFP4 experts only, FP8 KV", "cnn_dailymail + Nemotron-v2"),
    "gemma4-cyankiwi-awq": ("AWQ INT4 (W4A16)", "not documented"),
    "gemma4-redhat-nvfp4": ("NVFP4 all linear layers", "English (UltraChat)"),
    "gemma4-redhat-fp8": ("FP8 dynamic", "none"),
    "gemma4-unsloth-udq4km": ("GGUF UD-Q4_K_M", "importance matrix"),
    "gemma4-unsloth-udq4kxl": ("GGUF UD-Q4_K_XL", "importance matrix"),
}
FOUR_BIT_VLLM = ["qwen38-unsloth-nvfp4", "qwen38-cyankiwi-awq", "qwen38-radixark-nvfp4", "qwen38-nvidia-nvfp4",
                 "gemma4-nvidia-nvfp4", "gemma4-cyankiwi-awq", "gemma4-redhat-nvfp4"]
GGUF_XL = {"qwen38": "qwen38-unsloth-udq4kxl", "gemma4": "gemma4-unsloth-udq4kxl"}
PREREGISTERED = [("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4", "Gemma"),
                 ("qwen38-radixark-nvfp4", "qwen38-nvidia-nvfp4", "Qwen")]
KV_CONTROLLED = [("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4@kvbf16", "Gemma"),
                 ("qwen38-radixark-nvfp4@kvbf16", "qwen38-nvidia-nvfp4", "Qwen")]


# ------------------------------------------------------------------------------------------------------- helpers
def role(name):
    ckpt, tag = VS.split_name(name)
    if ckpt.endswith("-gguf-bf16"):
        return "engine control"        # BF16 GGUF in llama.cpp, compared with BF16 in vLLM
    if ckpt.endswith("-bf16"):
        return "reference"
    if tag or ckpt in VS.DERIVED:
        return "control"
    return "quantized"


def short_rev(name):
    i = VS.info(name)
    return (i.get("revision") or "")[:7]


def num(x, nd):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def signed(x, nd):
    return "–" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}".replace("-", "−")


def ci_txt(c, nd=1, scale=1.0):
    if not c or c[0] is None or not np.isfinite(c[0]):
        return "–"
    return f"{scale * c[0]:.{nd}f} [{scale * c[1]:.{nd}f}, {scale * c[2]:.{nd}f}]"


def label(name):
    i = VS.info(name)
    if i["checkpoint"] in VS.DERIVED:
        return f"{name} (derived from `{VS.info(i['source'])['repo']}`)"
    s = f"`{i['repo']}`"
    if i.get("file"):
        m = re.search(r"(UD-Q4_K_[A-Z]+)", i["file"])
        s += f" {m.group(1)}" if m else (" BF16" if "BF16" in i["file"] else "")
    s += f" @ `{short_rev(name)}`"
    if i["tag"]:
        s += f" ({VS.TAGS[i['tag']]['what']})"
    return s


# ----------------------------------------------------------------------------------------------- bits per weight
def bpw_from_log(log: Path):
    """GGUF: llama.cpp's reported BPW. vLLM: loaded weight memory / text-model parameter count (llama.cpp's count of
    the BF16 GGUF of the same base model)."""
    gib, bpw, params, cur = {}, {}, {}, None
    for line in log.open(errors="replace"):
        m = re.match(r"=== \[.*\] run (\S+)", line)
        if m:
            cur = m.group(1)
            continue
        m = re.search(r"Model loading took ([\d.]+) GiB", line)
        if m and cur and cur not in gib:
            gib[cur] = float(m.group(1))
        m = re.search(r"file size\s*=\s*([\d.]+) GiB \(([\d.]+) BPW\)", line)
        if m and cur and cur not in bpw:
            gib[cur], bpw[cur] = float(m.group(1)), float(m.group(2))
        m = re.search(r"model params\s*=\s*([\d.]+) B", line)
        if m and cur:
            params[cur.split("-")[0]] = float(m.group(1))
    for v, g in gib.items():
        if v not in bpw and v.split("-")[0] in params:
            bpw[v] = g * 8 * 2 ** 30 / (params[v.split("-")[0]] * 1e9)
    return {v: round(x, 4) for v, x in sorted(bpw.items()) if v in VS.VARIANTS}


# ------------------------------------------------------------------------------------------------------ compute
def compute(results: Path, data: Path, bpw: dict):
    per_lang, rows, pooled, refs = [], [], {}, {}
    for base in BASES:
        P = A.pooled(results, base, data)
        pooled[base] = P
        for ref, _, vs in A.report_groups(results, base):
            for v in vs:
                refs[v] = ref
                langs, meta = A.analyze(results, ref, v)
                cells = []
                for lang in CODES:
                    r = langs.get(lang)
                    if not r:
                        continue
                    row = {"variant": v, "reference": ref, "lang": lang, "lang_name": INFO[lang]["name"],
                           "major": lang in CORE}
                    for k, scale in (("kl_own", 1000.0), ("gap", 1.0), ("dnll_rel", 1.0), ("dtop1", 1.0),
                                     ("dnll_rel_refchat", 1.0), ("dtop1_refchat", 1.0)):
                        x = r.get(k)
                        row[k] = scale * x[0] if x else None
                        row[f"{k}_lo"] = scale * x[1] if x else None
                        row[f"{k}_hi"] = scale * x[2] if x else None
                    for b in BENCHES:
                        x = r.get(f"d_{b}")
                        row[f"d_{b}"], row[f"d_{b}_lo"], row[f"d_{b}_hi"] = x if x else (None, None, None)
                        acc = r.get(f"acc_{b}")
                        row[f"acc_{b}"], row[f"acc_{b}_ref"] = acc if acc else (None, None)
                        row[f"flip_{b}"] = r.get(f"flip_{b}")
                        row[f"n_{b}"] = r.get(f"n_{b}")
                        if x:
                            cells.append(x)
                    per_lang.append(row)
                pv = P["variants"].get(v, {})
                ckpt = VS.info(v)["checkpoint"]
                fmt, cal = CHECKPOINT_INFO.get(ckpt, (VS.info(v).get("fmt", ""), ""))
                vl = [x for x in per_lang if x["variant"] == v]
                dn = [x["dnll_rel"] for x in vl if x["lang"] != "en" and x["dnll_rel"] is not None]
                dt = [x["dtop1"] for x in vl if x["lang"] != "en" and x["dtop1"] is not None]
                den = [x["dnll_rel"] for x in vl if x["lang"] == "en" and x["dnll_rel"] is not None]
                cmean = lambda k, en: ([x[k] for x in vl if (x["lang"] == "en") == en and x[k] is not None] or [None])
                cn = lambda k: float(np.mean(cmean(k, False))) if cmean(k, False)[0] is not None else None
                kl_en, kl_non = pv.get("kl_en_ci"), pv.get("kl_nonen_mean_ci")
                i = VS.info(v)
                rows.append({
                    "variant": v, "base": base, "checkpoint": ckpt, "tag": i["tag"] or "", "role": role(v),
                    "repo": i.get("repo", ""), "revision": i.get("revision", ""), "file": i.get("file", ""),
                    "runtime": i.get("runtime", ""), "format": fmt, "calibration": cal, "reference": ref,
                    "bpw": bpw.get(ckpt),
                    "kl_en": 1000 * kl_en[0] if kl_en else None,
                    "kl_en_lo": 1000 * kl_en[1] if kl_en else None, "kl_en_hi": 1000 * kl_en[2] if kl_en else None,
                    "kl_nonen": 1000 * kl_non[0] if kl_non else None,
                    "kl_nonen_lo": 1000 * kl_non[1] if kl_non else None,
                    "kl_nonen_hi": 1000 * kl_non[2] if kl_non else None,
                    "geo_gap": (pv.get("geo_gap") or [None])[0],
                    "geo_gap_lo": (pv.get("geo_gap") or [None, None])[1] if pv.get("geo_gap") else None,
                    "geo_gap_hi": (pv.get("geo_gap") or [None, None, None])[2] if pv.get("geo_gap") else None,
                    "major_gap": pv.get("core_median_gap_no_translation"),
                    "major_gap_all_kinds": pv.get("core_median_gap_all_kinds"),
                    "mean_dacc": float(np.mean([c[0] for c in cells])) if cells else None,
                    "sig_drops": int(sum(c[2] < 0 for c in cells)) if cells else None,
                    "sig_gains": int(sum(c[1] > 0 for c in cells)) if cells else None,
                    "acc_cells": len(cells),
                    "ref_text_source": meta["ref_text_source"] or "",
                    "dnll_rel_en": den[0] if den else None,
                    "dnll_rel_nonen": float(np.mean(dn)) if dn else None,
                    "dtop1_nonen": float(np.mean(dt)) if dt else None,
                    "ref_chat_source": meta.get("ref_chat_source") or "",
                    "dnll_rel_refchat_en": cmean("dnll_rel_refchat", True)[0],
                    "dnll_rel_refchat_nonen": cn("dnll_rel_refchat"),
                    "dtop1_refchat_en": cmean("dtop1_refchat", True)[0],
                    "dtop1_refchat_nonen": cn("dtop1_refchat"),
                })
    order = {n: k for k, n in enumerate(list(VS.VARIANTS) + list(VS.DERIVED))}
    rows.sort(key=lambda r: (BASES.index(r["base"]), order.get(r["checkpoint"], 99), r["tag"]))
    return rows, per_lang, pooled, refs


def contrast_rows(pooled):
    out = []
    for base, P in pooled.items():
        for c in P["contrasts"]:
            out.append({"base": base, "a": c["a"], "b": c["b"], "why": c["why"],
                        "ratio_en": c["ratio_en"][0], "ratio_en_lo": c["ratio_en"][1], "ratio_en_hi": c["ratio_en"][2],
                        "ratio_nonen": c["ratio_nonen"][0], "ratio_nonen_lo": c["ratio_nonen"][1],
                        "ratio_nonen_hi": c["ratio_nonen"][2],
                        "did": c["did"][0], "did_lo": c["did"][1], "did_hi": c["did"][2]})
        for c in P.get("calib_lang_test", []):
            out.append({"base": base, "a": c["a"], "b": c["b"],
                        "why": "calibration-language subset: KL ratio in " + ", ".join(c["calib_langs"])
                               + " over the other non-English languages",
                        "did": c["did"][0], "did_lo": c["did"][1], "did_hi": c["did"][2]})
    return out


def tail_rows(pooled):
    return [{"variant": v, **t} for P in pooled.values() for v, r in P["variants"].items() if r.get("tail")
            for t in [r["tail"]]]


def decomposition_rows(pooled):
    return [{"base": b, **{k: (v if not isinstance(v, list) else v[0]) for k, v in r.items()},
             **{f"{k}_lo": v[1] for k, v in r.items() if isinstance(v, list)},
             **{f"{k}_hi": v[2] for k, v in r.items() if isinstance(v, list)}}
            for b, P in pooled.items() for r in P.get("decomposition", [])]


# ------------------------------------------------------------------------------------------------------- render
def render(rows, per_lang, pooled):
    byname = {r["variant"]: r for r in rows}
    quant = [r for r in rows if r["role"] == "quantized"]
    kv = {r["checkpoint"]: r for r in rows if r["tag"] == "kvbf16"}
    blocks = {}

    # findings
    gaps4 = [byname[v]["major_gap"] for v in FOUR_BIT_VLLM + list(GGUF_XL.values()) + ["qwen38-unsloth-udq4km",
             "gemma4-unsloth-udq4km"] if v in byname and byname[v]["major_gap"] is not None]
    F = []
    if gaps4 and "qwen38-fp8" in byname:
        F.append(f"- Across the 19 major non-English languages, the 4-bit checkpoints diverge {min(gaps4):.2f}x to "
                 f"{max(gaps4):.2f}x as much as in English (median language, translation prompts excluded); the "
                 f"official Qwen FP8 checkpoint {byname['qwen38-fp8']['major_gap']:.2f}x.")
    if quant:
        # instruction prompts only: the ten added languages get a different prompt mix (Controls, V2), so a ranking
        # pooled over prompt kinds is not reported
        tails = [t for t in tail_rows(pooled) if t["variant"] in byname and byname[t["variant"]]["role"] == "quantized"]
        if tails:
            top3 = sum(t["both_top3"] for t in tails)
            zu = [t["zu_over_core"] for t in tails]
            is_ = [t["is_over_core"] for t in tails]
            F.append(f"- On instruction prompts, which every language has, Zulu and Icelandic are both in the top three "
                     f"of 30 languages in {top3} of {len(tails)} checkpoints, at {min(zu):.2f}x to {max(zu):.2f}x (Zulu) "
                     f"and {min(is_):.2f}x to {max(is_):.2f}x (Icelandic) the major-language median.")
    cons = {(c["a"], c["b"]): c for P in pooled.values() for c in P["contrasts"]}
    pre = [f"{nm} {c['did'][0]:.2f}x [{c['did'][1]:.2f}, {c['did'][2]:.2f}]" for a, b, nm in PREREGISTERED
           if (c := cons.get((a, b)))]
    if pre:
        F.append("- Non-English penalty of the English-calibrated NVFP4 checkpoint relative to its counterpart "
                 "calibrated on mixed or multilingual data (difference in differences, 1 = no difference): "
                 + "; ".join(pre) + ".")
    kvc = [f"{nm} {c['did'][0]:.2f}x [{c['did'][1]:.2f}, {c['did'][2]:.2f}]" for a, b, nm in KV_CONTROLLED
           if (c := cons.get((a, b)))]
    if kvc:
        F.append("- The same contrasts with both sides on a BF16 KV cache: " + "; ".join(kvc) + ".")
    kvx = [c for P in pooled.values() for c in P["contrasts"] if c["why"].startswith("KV cache effect")]
    if kvx:
        lo_, hi_ = min(kvx, key=lambda c: c["ratio_nonen"][0]), max(kvx, key=lambda c: c["ratio_nonen"][0])
        ci3 = lambda c: f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"
        neutral = all(c["did"][1] <= 1 <= c["did"][2] for c in kvx)
        F.append(f"- The FP8 KV cache that vLLM selects by default for {len(kvx)} checkpoints multiplies their "
                 f"non-English KL by {ci3(lo_['ratio_nonen'])} to {ci3(hi_['ratio_nonen'])} compared with the same "
                 f"checkpoint on a BF16 KV cache"
                 + ("; the difference in differences includes 1 for all of them." if neutral else "."))
    same = [(cons.get(("gemma4-redhat-nvfp4", b)), t) for b, t in (("gemma4-nvidia-nvfp4", "as served"),
                                                                   ("gemma4-nvidia-nvfp4@kvbf16",
                                                                    "with both on a BF16 KV cache"))]
    same = [f"{c['ratio_nonen'][0]:.2f}x [{c['ratio_nonen'][1]:.2f}, {c['ratio_nonen'][2]:.2f}] {t}" for c, t in same
            if c]
    if same:
        F.append("- The two NVFP4 checkpoints of Gemma 4 differ in non-English KL by " + " and ".join(same) + ".")
    dec = {d["variant"]: d for P in pooled.values() for d in P.get("decomposition", [])}
    fused = cons.get(("gemma4-redhat-nvfp4-dqfused", "gemma4-redhat-nvfp4-dq"))
    if "gemma4-redhat-nvfp4@w4a16" in dec and "gemma4-redhat-nvfp4-dq" in dec and fused:
        w, d = dec["gemma4-redhat-nvfp4@w4a16"]["nonen_ratio_to_w4a4"], dec["gemma4-redhat-nvfp4-dq"]["nonen_ratio_to_w4a4"]
        F.append(f"- `RedHatAI/gemma-4-26B-A4B-it-NVFP4`: with BF16 activations (Marlin) its non-English KL is "
                 f"{w[0]:.3f}x [{w[1]:.3f}, {w[2]:.3f}] of the W4A4 value, with its weights dequantized offline "
                 f"{d[0]:.3f}x [{d[1]:.3f}, {d[2]:.3f}]; vLLM's shared scale for fused projections changes KL by a "
                 f"factor of {fused['ratio_nonen'][0]:.3f} [{fused['ratio_nonen'][1]:.3f}, "
                 f"{fused['ratio_nonen'][2]:.3f}].")
        wn = cons.get(("gemma4-redhat-nvfp4-dq", "gemma4-nvidia-nvfp4@kvbf16"))
        if wn:
            F[-1] = F[-1] + (f" Its dequantized weights alone diverge {wn['ratio_nonen'][0]:.2f}x "
                                  f"[{wn['ratio_nonen'][1]:.2f}, {wn['ratio_nonen'][2]:.2f}] as much as "
                                  f"`nvidia/Gemma-4-26B-A4B-NVFP4` in total (BF16 KV cache).")
    ratios = []
    for base, xl in GGUF_XL.items():
        if xl in byname and byname[xl]["kl_nonen"]:
            ratios += [byname[v]["kl_nonen"] / byname[xl]["kl_nonen"] for v in FOUR_BIT_VLLM
                       if v.startswith(base) and v in byname and byname[v]["kl_nonen"]]
    if ratios:
        F.append(f"- The NVFP4 and AWQ checkpoints diverge {min(ratios):.1f}x to {max(ratios):.1f}x as much from BF16 "
                 f"outside English as the Unsloth UD-Q4_K_XL GGUF of the same model.")
    if quant:
        cells = sum(r["acc_cells"] for r in quant)
        drops = sum(r["sig_drops"] or 0 for r in quant)
        gains = sum(r["sig_gains"] or 0 for r in quant)
        ctl = [r for r in rows if r["role"] == "engine control"]
        s = (f"- Of {cells:,} checkpoint, language and benchmark accuracy cells, {drops} show a drop and {gains} a gain "
             f"whose 95% interval excludes zero")
        if ctl:
            cd, cg = sum(r["sig_drops"] or 0 for r in ctl), sum(r["sig_gains"] or 0 for r in ctl)
            s += (f"; the BF16 weights run in llama.cpp instead of vLLM give {cd} drop{'s' * (cd != 1)} and {cg} "
                  f"gain{'s' * (cg != 1)} in {sum(r['acc_cells'] for r in ctl)} cells")
        F.append(s + ".")
    blocks["findings"] = "\n".join(F)

    # summary table
    has_kv = bool(kv)
    head = ("| checkpoint @ revision | format | calibration (as documented) | BPW | KL English | KL non-English | "
            "major-language gap | mean Δ accuracy (pts) | significant drops |"
            + (" KL non-English, BF16 KV cache |" if has_kv else ""))
    L = [head, "|---|---|---|---:|---:|---:|---:|---:|---:|" + ("---:|" if has_kv else "")]
    for r in quant:
        k = kv.get(r["checkpoint"])
        kvt = (ci_txt((k["kl_nonen"], k["kl_nonen_lo"], k["kl_nonen_hi"])) if k else
               ("n/a" if r["runtime"] == "gguf" else "as measured"))
        L.append(f"| {label(r['variant'])} | {r['format']} | {r['calibration']} | {num(r['bpw'], 2)} | "
                 f"{num(r['kl_en'], 1)} | {ci_txt((r['kl_nonen'], r['kl_nonen_lo'], r['kl_nonen_hi']))} | "
                 f"{num(r['major_gap'], 2)} | {signed(r['mean_dacc'], 2)} | {r['sig_drops']} of {r['acc_cells']} |"
                 + (f" {kvt} |" if has_kv else ""))
    blocks["summary"] = "\n".join(L)

    # engine controls
    L = ["| BF16 GGUF in llama.cpp vs BF16 in vLLM | KL English | KL non-English | largest absolute per-language KL | "
         "significant accuracy changes |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        if r["role"] != "engine control":
            continue
        mx = max((abs(x["kl_own"]) for x in per_lang if x["variant"] == r["variant"] and x["kl_own"] is not None),
                 default=float("nan"))
        L.append(f"| {label(r['variant'])} | {signed(r['kl_en'], 1)} | "
                 f"{ci_txt((r['kl_nonen'], r['kl_nonen_lo'], r['kl_nonen_hi'])).replace('-', '−')} | {num(mx, 1)} | "
                 f"{(r['sig_drops'] or 0) + (r['sig_gains'] or 0)} of {r['acc_cells']} |")
    blocks["controls"] = "\n".join(L)

    # contrasts
    L = ["| A | B | comparison | KL ratio English | KL ratio non-English | difference in differences |",
         "|---|---|---|---:|---:|---:|"]
    for c in contrast_rows(pooled):
        if "ratio_en" not in c:
            continue
        L.append(f"| {c['a']} | {c['b']} | {c['why']} | {ci_txt((c['ratio_en'], c['ratio_en_lo'], c['ratio_en_hi']), 2)}"
                 f" | {ci_txt((c['ratio_nonen'], c['ratio_nonen_lo'], c['ratio_nonen_hi']), 2)} | "
                 f"{ci_txt((c['did'], c['did_lo'], c['did_hi']), 2)} |")
    for c in contrast_rows(pooled):
        if "ratio_en" in c:
            continue
        L += ["", f"Calibration-language subset test, {c['a']} vs {c['b']}: the KL ratio in German, Spanish, French, "
                  f"Japanese and Chinese (the non-English languages of nvidia's calibration data) over the other 24 "
                  f"non-English languages is {ci_txt((c['did'], c['did_lo'], c['did_hi']), 2)}."]
    blocks["contrasts"] = "\n".join(L)

    # tail
    L = ["| checkpoint | Zulu / major median | Icelandic / major median | Zulu rank | Icelandic rank | "
         "Zulu per nat of entropy | Icelandic per nat of entropy |", "|---|---:|---:|---:|---:|---:|---:|"]
    for t in tail_rows(pooled):
        if t["variant"] in byname and byname[t["variant"]]["role"] == "quantized":
            L.append(f"| {label(t['variant'])} | {t['zu_over_core']:.2f} | {t['is_over_core']:.2f} | {t['zu_rank']} | "
                     f"{t['is_rank']} | {t['zu_per_entropy_over_core']:.2f} | {t['is_per_entropy_over_core']:.2f} |")
    blocks["tail"] = "\n".join(L)

    # reference text: raw documents where the BF16 reference passes the validity rule (Qwen3.8); the chat-wrapped
    # documents for Gemma 4, where only top-1 agreement is shown (README.md, Controls: V18)
    L = ["| checkpoint | vs | ΔNLL English (%) | ΔNLL non-English, mean (%) | Δ top-1 non-English, mean (pts) |",
         "|---|---|---:|---:|---:|"]
    chat, missing = [], []
    for r in rows:
        if r["role"] not in ("quantized", "control", "engine control"):
            continue
        if r["ref_chat_source"] and r["dtop1_refchat_nonen"] is not None:
            chat.append(r)
        elif r["ref_text_source"] and r["dnll_rel_nonen"] is not None:
            L.append(f"| {label(r['variant'])} | {r['reference']} | {signed(r['dnll_rel_en'], 2)} | "
                     f"{signed(r['dnll_rel_nonen'], 2)} | {signed(r['dtop1_nonen'], 2)} |")
        else:
            missing.append(r["variant"])
    if chat:
        L += ["", "Gemma 4, documents as the model's reply inside its chat template (format `reply_empty`, scored from "
                  "the first document token):", "",
              "| checkpoint | vs | Δ top-1 English (pts) | Δ top-1 non-English, mean (pts) |", "|---|---|---:|---:|"]
        L += [f"| {label(r['variant'])} | {r['reference']} | {signed(r['dtop1_refchat_en'], 2)} | "
              f"{signed(r['dtop1_refchat_nonen'], 2)} |" for r in chat]
    if missing:
        L += ["", f"Not shown: {len(missing)} variants scored on their own samples only (KV-cache and decomposition "
                  f"controls) or without a valid reference-text format on both sides."]
    blocks["reference_text"] = "\n".join(L)

    # decomposition
    dec = decomposition_rows(pooled)
    if dec:
        L = ["| variant | KL English | KL non-English | non-English ratio to W4A4 | English ratio to W4A4 |",
             "|---|---:|---:|---:|---:|"]
        for d in dec:
            L.append(f"| {d['variant']} | {1000 * d['kl_en']:.1f} | {1000 * d['kl_nonen_mean']:.1f} | "
                     f"{ci_txt((d['nonen_ratio_to_w4a4'], d['nonen_ratio_to_w4a4_lo'], d['nonen_ratio_to_w4a4_hi']), 3)}"
                     f" | {ci_txt((d['en_ratio_to_w4a4'], d['en_ratio_to_w4a4_lo'], d['en_ratio_to_w4a4_hi']), 3)} |")
        blocks["decomposition"] = "\n".join(L)
    else:
        blocks["decomposition"] = ("RedHat NVFP4 decomposition: not in this result set (`run_followup.sh`, stage "
                                   "`v6`).")

    # accuracy intervals (Limitations): full width of the 95% interval of the per-language accuracy change against
    # the reference, median over every variant and language that has the benchmark (results/tables/per_language.csv)
    names = {"belebele": "Belebele", "gmmlu_lite": "Global-MMLU-Lite", "include": "INCLUDE", "mgsm": "MGSM"}
    wid, ns = {}, []
    for b in names:
        w = [r[f"d_{b}_hi"] - r[f"d_{b}_lo"] for r in per_lang
             if r.get(f"d_{b}_lo") is not None and r.get(f"d_{b}_hi") is not None
             and math.isfinite(r[f"d_{b}_lo"]) and math.isfinite(r[f"d_{b}_hi"])]
        ns += [r[f"n_{b}"] for r in per_lang if r.get(f"n_{b}") is not None and math.isfinite(r[f"n_{b}"])]
        if w:
            wid[b] = float(np.median(w))
    if wid and ns:
        lo_b, hi_b = min(wid, key=wid.get), max(wid, key=wid.get)
        tie = [names[b] for b in wid if round(wid[b], 1) == round(wid[hi_b], 1)]
        blocks["accuracy_intervals"] = (
            f"- Accuracy cells have {int(min(ns))} to {int(max(ns))} items. The 95% interval of a cell's accuracy "
            f"change against its reference (not of the accuracy level) is about {round(wid[lo_b]):.0f} to "
            f"{round(wid[hi_b]):.0f} points wide: median full width {wid[lo_b]:.1f} on {names[lo_b]} to "
            f"{wid[hi_b]:.1f} on {' and '.join(tie)}. MGSM uses greedy chain of thought, which changes answers between "
            f"engines running the same weights.")
    return blocks


# ----------------------------------------------------------------------------------------------------- outputs
def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None or (isinstance(v, float) and not math.isfinite(v)) else
                            (round(v, 6) if isinstance(v, float) else v)) for k, v in r.items()})


def blocks_md(blocks):
    return "\n\n".join(f"<!-- BEGIN GENERATED: {k} -->\n{v}\n<!-- END GENERATED: {k} -->" for k, v in blocks.items()) + "\n"


def parse_blocks(text):
    return {k: v.strip("\n") for k, v in
            re.findall(r"<!-- BEGIN GENERATED: (\w+) -->(.*?)<!-- END GENERATED: \1 -->", text, re.S)}


def update_readme(readme: Path, blocks):
    text = readme.read_text(encoding="utf-8")
    for k, v in blocks.items():
        pat = re.compile(rf"<!-- BEGIN GENERATED: {k} -->.*?<!-- END GENERATED: {k} -->", re.S)
        if not pat.search(text):
            raise SystemExit(f"{readme}: no generated block '{k}'")
        text = pat.sub(lambda _: f"<!-- BEGIN GENERATED: {k} -->\n{v}\n<!-- END GENERATED: {k} -->", text)
    readme.write_text(text, encoding="utf-8")


DOLLY = "aya_evaluation_suite:dolly"


# Per-item accuracy without the predicted answers: `pred` together with `correct` would reveal the answer key of
# the source sets (Belebele and MGSM are CC-BY-SA-4.0), so only booleans are exported. `same_answer_as_reference`
# uses analyze.task_metrics' rule (string equality of the parsed answers, items present in both); it is empty for
# the BF16 roots, which have no reference.
def item_rows(results: Path, refs, fname, cols):
    frames = {}
    for v in sorted(set(refs) | set(refs.values())):
        if (results / v / fname).exists():
            frames[v] = pd.read_parquet(results / v / fname, columns=cols + ["pred", "correct"])
    parts = []
    for v, m in frames.items():
        r = refs.get(v)
        same = pd.Series(pd.NA, index=m.index, dtype="boolean")
        if r in frames:
            rp = frames[r].set_index("id").pred.astype(str)
            hit = m.id.isin(rp.index)
            same[hit] = (m.pred.astype(str)[hit].values == rp.loc[m.id[hit]].values)
        parts.append(pd.DataFrame({"variant": v, **{c: m[c].values for c in cols}, "correct": m.correct.values,
                                   "reference": r if r in frames else None, "same_answer_as_reference": same.values}))
    return pd.concat(parts, ignore_index=True)


def hf_export(out: Path, results: Path, data: Path, rows, per_lang, contrasts, refs):
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "checkpoints.parquet", index=False)
    pd.DataFrame(per_lang).to_parquet(out / "per_language.parquet", index=False)
    pd.DataFrame(contrasts).to_parquet(out / "contrasts.parquet", index=False)
    kinds = A.prompt_kinds(data) or {}
    frames = {v: A.load_seq_frame(results / v) for v in set(refs) | set(refs.values())}
    kl, ref_items = [], []
    for v, r in refs.items():
        if role(v) == "reference":
            continue
        Rf, Vf = frames[r], frames[v]
        own = Rf[Rf.set == "own"]
        if not own.index.isin(Vf.index).all():
            continue
        o = Vf.loc[own.index]
        ok = o.n.values == own.n.values
        prompt = [i.rsplit("#", 1)[0] for i in own.index]
        kl.append(pd.DataFrame({
            "variant": v, "reference": r, "id": own.index, "prompt_id": prompt,
            "sample": [int(i.rsplit("#s", 1)[1]) for i in own.index], "lang": own.lang.values,
            "kind": [kinds.get(p) for p in prompt], "n_tok": own.n.values,
            "logp_reference": own.slp.values, "logp_variant": o.slp.values,
            "kl_sum": own.slp.values - o.slp.values})[ok])
        for src in [A.ref_text_source(results / r, results / v), A.refchat_source(results / r, results / v)[0]]:
            if not src:
                continue
            RR = A.load_seq_frame(results / r, src)
            VV = A.load_seq_frame(results / v, src)
            RR = RR[(RR.set == "ref") & RR.index.isin(VV.index)]
            VV = VV.loc[RR.index]
            ok = VV.n.values == RR.n.values
            if not len(RR):
                continue
            ref_items.append(pd.DataFrame({
                "variant": v, "reference": r, "source_file": src, "doc_id": RR.index, "lang": RR.lang.values,
                "n_tok": RR.n.values, "logp_reference": RR.slp.values, "logp_variant": VV.slp.values,
                "top1_reference": RR.top1.values, "top1_variant": VV.top1.values})[ok])
    pd.concat(kl, ignore_index=True).to_parquet(out / "kl_items.parquet", index=False)
    if ref_items:
        pd.concat(ref_items, ignore_index=True).to_parquet(out / "reference_text_items.parquet", index=False)
    item_rows(results, refs, "mc.parquet", ["id", "lang", "bench", "item"]).to_parquet(
        out / "multiple_choice_items.parquet", index=False)
    item_rows(results, refs, "mgsm.parquet", ["id", "lang", "item"]).to_parquet(out / "mgsm_items.parquet", index=False)
    cp = data / "chat_prompts.jsonl"
    if cp.exists():
        with open(cp, encoding="utf-8") as f, open(out / "prompts.jsonl", "w", encoding="utf-8") as g:
            for line in f:
                r = json.loads(line)
                r["license_note"] = ("Dolly-15k prompt (CC-BY-SA-3.0), translated with NLLB in the Aya Evaluation "
                                     "Suite" if DOLLY in r["source"] else "")
                if "Global-MMLU" in r["source"]:
                    r["license_note"] = "translation of MMLU (MIT)"
                if "m-ArenaHard" in r["source"]:
                    r["license_note"] = "Google-Translate (v3) translation of an arena-hard-auto v0.1 prompt"
                g.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, help="per-variant results directory (run 1, or merged with the follow-up)")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--log", type=Path, help="run_audit.sh log: (re)writes results/bpw.json")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--readme", type=Path, help="rewrite the generated blocks of this README")
    ap.add_argument("--hf", type=Path, help="write the Hugging Face dataset files here")
    ap.add_argument("--check", action="store_true", help="README.md blocks must equal results/readme_tables.md")
    a = ap.parse_args()
    if a.check:
        want = parse_blocks((a.out / "readme_tables.md").read_text(encoding="utf-8"))
        have = parse_blocks((a.readme or HERE / "README.md").read_text(encoding="utf-8"))
        bad = [k for k in want if have.get(k) != want[k]]
        print("README tables match results/readme_tables.md" if not bad else f"README blocks differ: {bad}")
        sys.exit(1 if bad else 0)
    if a.results is None:
        ap.error("--results is required")
    bpw_path = a.out / "bpw.json"
    if a.log:
        bpw_path.parent.mkdir(parents=True, exist_ok=True)
        bpw_path.write_text(json.dumps(bpw_from_log(a.log), indent=1) + "\n")
    if not bpw_path.exists():
        bpw_path = HERE / "results" / "bpw.json"
    bpw = json.loads(bpw_path.read_text()) if bpw_path.exists() else {}
    rows, per_lang, pooled, refs = compute(a.results, a.data, bpw)
    con = contrast_rows(pooled)
    t = a.out / "tables"
    write_csv(t / "checkpoints.csv", rows)
    write_csv(t / "per_language.csv", per_lang)
    write_csv(t / "contrasts.csv", con)
    write_csv(t / "tail.csv", tail_rows(pooled))
    dec = decomposition_rows(pooled)
    if dec:
        write_csv(t / "decomposition.csv", dec)
    blocks = render(rows, per_lang, pooled)
    (a.out / "readme_tables.md").write_text(blocks_md(blocks), encoding="utf-8")
    if a.readme:
        update_readme(a.readme, blocks)
    if a.hf:
        hf_export(a.hf, a.results, a.data, rows, per_lang, con, refs)
    print(f"[tables] {len(rows)} variants, {len(per_lang)} language rows, {len(con)} contrasts -> {a.out}")


if __name__ == "__main__":
    main()
