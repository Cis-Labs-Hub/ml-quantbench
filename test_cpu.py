"""CPU tests for the ML-QuantBench harness with synthetic fixtures (no GPU, no model weights).

  python test_cpu.py

1. run-1 analysis: a fake 'quant' loses 0.01 nats/token on English and 0.03 elsewhere, 2 MC points on English vs 6
   elsewhere; the analysis must recover gap ~3x, the right signs, and render without placeholders (legacy and new).
2. follow-up control run: BOS prefix per tokenizer family (fakes; the real Gemma 4 / Qwen3.8 tokenizers too when they
   download without auth), prompt-clustered bootstrap against a hand-computed case, pooled tables (geo-gap, DiD,
   KV and RedHat decomposition, within-kind tail, BOS-corrected reference text), variant tags, reference pairing,
   LID siblings, GGUF finish field, chain assertions (followup_checks.py), offline NVFP4 dequantization on a tiny fake
   checkpoint and on the real tensor names (fixtures/), meta.json merging; chat-wrapped reference text (refchat.py:
   formats, validity rule, document preparation and id checks, diagnostic records, analysis), and the chain's
   handling of a crash at interpreter shutdown after complete outputs (TEARDOWN_CRASH) and of the refchat stage.
3. integration, when run-1 results are present (QB_RESULTS, default results_raw/; run 1 merged with the follow-up
   works too): `analyze.py --legacy-ci` writes the same per-variant tables that checks.py computes in memory, and
   --pooled reproduces checks.py's published values for both base models.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import followup_checks  # noqa: E402,F401  (import check)
import lid  # noqa: E402
import prepare  # noqa: E402
import variants as VS  # noqa: E402
from langs import CODES  # noqa: E402
from qb_gguf import finish_reason  # noqa: E402
from qb_vllm import parse_answer, score_seqs, update_meta  # noqa: E402

FAILS = []
SKIPS = []


def check(name, cond, info=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")
    if not cond:
        FAILS.append(name)


def skip(name, why):
    print(f"[SKIP] {name}: {why}")
    SKIPS.append(name)


# ------------------------------------------------------------------------------------------------- 1. run-1 tests
def h(*x):
    """stable seed (Python's hash() of strings changes per process, which made run 1's fixture flaky)"""
    return zlib.crc32(repr(x).encode())


def fake(root: Path):
    langs = CODES[:6]
    for name, extra in (("ref", None), ("var", True)):
        d = root / name
        d.mkdir(parents=True)
        rows, mc, mg = [], [], []
        for l in langs:
            loss = 0.0 if not extra else (0.01 if l == "en" else 0.03)
            for st in ("own", "ref"):
                for k in range(40):
                    r2 = np.random.default_rng(h(l, st, k))
                    base = -np.abs(r2.normal(1.5, 0.5, 200))
                    noise = np.random.default_rng(h(l, st, k, name)).normal(0, 0.05, 200)
                    lp = base - loss + (noise if extra else 0)
                    rid = f"{l}-{st}-{k // 2}#s{k % 2}" if st == "own" else f"{l}-{st}-{k}"
                    rows.append({"id": rid, "lang": l, "set": st, "n_tok": 200, "chars": 800,
                                 "logprobs": lp.tolist(), "top1": (r2.random(200) < 0.5).tolist()})
            drop = 0 if not extra else (0.02 if l == "en" else 0.06)
            for k in range(400):
                r3 = np.random.default_rng(h(l, "mc", k))
                ok_ref = r3.random() < 0.8
                ok = ok_ref and not (extra and r3.random() < drop / 0.8)
                mc.append({"id": f"{l}-mc-{k}", "lang": l, "bench": "belebele", "item": str(k), "answer": 0,
                           "pred": 0 if ok else 1, "correct": ok, "format_ok": True, "lp": [0, -1, -2, -3]})
                mg.append({"id": f"{l}-mgsm-{k}", "lang": l, "item": str(k), "gold": 1.0, "pred": 1.0 if ok else 2.0,
                           "correct": ok, "text": "", "finish": "stop"})
        pd.DataFrame(rows).to_parquet(d / "score.parquet")
        pd.DataFrame(mc).to_parquet(d / "mc.parquet")
        pd.DataFrame(mg).to_parquet(d / "mgsm.parquet")


def test_run1_analysis():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        fake(root)
        for mode in ("legacy", "new"):
            if mode == "legacy":
                per = analyze.analyze_legacy(root, "ref", "var")
            else:
                per, meta = analyze.analyze_run1_ref(root, "ref", "var")
            en, de = per["en"], per["de"]
            check(f"{mode}: kl_own en ~0.01", abs(en["kl_own"][0] - 0.01) < 0.003, en["kl_own"])
            check(f"{mode}: kl_own de ~0.03", abs(de["kl_own"][0] - 0.03) < 0.003, de["kl_own"])
            check(f"{mode}: gap de ~3x, CI excludes 2", 2.0 < de["gap"][1] and abs(de["gap"][0] - 3) < 0.6, de["gap"])
            check(f"{mode}: dnll_rel positive", de["dnll_rel"][0] > 0)
            check(f"{mode}: belebele drop en ~-2", -4 < en["d_belebele"][0] < -0.5, en["d_belebele"])
            check(f"{mode}: belebele drop de ~-6", -9 < de["d_belebele"][0] < -3.5, de["d_belebele"])
            s = analyze.summarize_variant(per)
            check(f"{mode}: summary counts langs with gap>=2", s["n_lang_gap_ge2_ci"] >= 4, s["n_lang_gap_ge2_ci"])
            json.dumps(analyze.jsonable(per))
        md = analyze.render_legacy("ref", ["var"], {"var": analyze.analyze_legacy(root, "ref", "var")})
        check("legacy render: no nan, has rows", "nan" not in md and "| German (`de`) |" in md)
        per, meta = analyze.analyze(root, "ref", "var")
        md = analyze.render("ref", ["var"], {"var": per}, {"var": meta})
        check("new render: no nan, has rows, no fidelity column", "nan" not in md and "| German (`de`) |" in md
              and "Fidelity" not in md)
        check("new: 'ref'/'var' are not BF16 references -> gap kept", "gap" in per["de"])
    check("parse 'Answer: 1,234'", parse_answer("so...\nAnswer: 1,234") == 1234.0)
    check("parse bold", parse_answer("**Answer:** 18") == 18.0 or parse_answer("Answer: **18**") == 18.0)
    check("parse fallback last number", parse_answer("the total is 42 eggs") == 42.0)
    check("parse none", parse_answer("no digits") is None)


# ---------------------------------------------------------------------------------------------- 2. follow-up tests
class FakeTok:
    def __init__(self, bos, add, chat_first, template=True):
        self.bos_token_id, self.add_bos_token, self._first = bos, add, chat_first
        self.chat_template = "x" if template else None

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, **kw):
        return ([self._first] if self._first is not None else []) + [100, 101, 102]


def test_bos():
    check("BOS: Gemma-like (bos 2, add_bos_token False, template starts with BOS) -> [2]",
          prepare.ref_prefix(FakeTok(2, False, 2)) == [2])
    check("BOS: Qwen-like (no bos token) -> []", prepare.ref_prefix(FakeTok(None, False, 248045)) == [])
    check("BOS: Llama-like (add_bos_token True) -> [1]", prepare.ref_prefix(FakeTok(1, True, 1)) == [1])
    check("BOS: bos defined but template does not use it -> []", prepare.ref_prefix(FakeTok(5, False, 7)) == [])
    check("BOS: no chat template, add_bos_token False -> []", prepare.ref_prefix(FakeTok(2, False, 2, False)) == [])
    if os.environ.get("QB_TEST_REAL_TOK", "1") == "0":
        skip("BOS real tokenizers", "QB_TEST_REAL_TOK=0")
        return
    try:
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # public repos only
        from transformers import AutoTokenizer
        g = AutoTokenizer.from_pretrained(VS.BASES["gemma4"]["model"], revision=VS.BASES["gemma4"]["revision"])
        q = AutoTokenizer.from_pretrained(VS.BASES["qwen38"]["model"], revision=VS.BASES["qwen38"]["revision"])
    except Exception as e:  # noqa: BLE001
        skip("BOS real tokenizers", f"download failed: {type(e).__name__}")
        return
    check("BOS real: Gemma 4 -> [<bos>=2]", prepare.ref_prefix(g) == [2] and g.convert_ids_to_tokens(2) == "<bos>",
          prepare.ref_prefix(g))
    check("BOS real: Gemma 4 run-1 rule gave none (the bug)",
          not ([g.bos_token_id] if g.bos_token_id is not None and getattr(g, "add_bos_token", True) else []))
    check("BOS real: Qwen3.8 -> [] (unchanged from run 1)", prepare.ref_prefix(q) == [])


def test_clustered_bootstrap():
    # clusters A = (num 1, den 2) x2 samples, B = (num 3, den 1). Resampling 2 clusters: AA -> 4/8 = 0.5 (p 1/4),
    # AB/BA -> 5/5 = 1 (p 1/2), BB -> 6/2 = 3 (p 1/4). Point 5/5 = 1; 2.5/97.5 percentiles: 0.5 and 3.
    num, den, cl = [1, 1, 3], [2, 2, 1], ["A", "A", "B"]
    p, lo, hi = analyze.boot_ratio_clustered(num, den, cl, np.random.default_rng(0))
    check("clustered bootstrap: hand-computed point and bounds", (p, lo, hi) == (1.0, 0.5, 3.0), (p, lo, hi))
    # 20 prompts x 2 identical samples: resampling prompts must give a CI ~sqrt(2) wider than resampling samples
    x = np.repeat(np.tile([0.0, 2.0], 10), 2)
    cl2 = np.repeat(np.arange(20), 2)
    _, a_lo, a_hi = analyze.boot_ratio_clustered(x, np.ones(40), cl2, np.random.default_rng(0))
    _, b_lo, b_hi = analyze.boot_ratio(x, np.ones(40), np.random.default_rng(0))
    check("clustered CI ~1.4x wider than sample-level when a prompt's samples agree",
          1.2 < (a_hi - a_lo) / (b_hi - b_lo) < 1.7, ((a_hi - a_lo), (b_hi - b_lo)))
    check("prompt_of joins the two samples of a prompt",
          list(analyze.prompt_of(["en-x#s0", "en-x#s1", "en-ref-y"])) == ["en-x", "en-x", "en-ref-y"])
    own = pd.DataFrame({"lang": ["en"] * 4 + ["de"] * 4, "n": [1] * 8},
                       index=["en-a#s0", "en-a#s1", "en-b#s0", "en-b#s1", "de-a#s0", "de-a#s1", "de-b#s0", "de-b#s1"])
    W = analyze.own_weights(own, np.random.default_rng(1))
    w_en = W[0][1]
    check("pooled weights: row 0 is the point estimate", (w_en[0] == 1).all())
    check("pooled weights: both samples of a prompt carry the same weight",
          (w_en[1:, 0] == w_en[1:, 1]).all() and (w_en[1:, 2] == w_en[1:, 3]).all())
    check("pooled weights: 2 prompts drawn per resample", (w_en[1:].sum(1) == 4).all())


def write_score(d: Path, rows, fname="score.parquet"):
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(d / fname)


def synth_pooled(root: Path, data: Path):
    """30 languages x 6 prompts x 2 samples x 20 tokens. Per-token loss of variant v in language l:
    level[v] * mult(l), mult(en) = 1, mult(other) = 1.2, zu/is x2 on 'instruct' prompts."""
    kinds = ["instruct", "instruct", "instruct", "translation", "chat", "reasoning"]
    data.mkdir(parents=True, exist_ok=True)
    with open(data / "chat_prompts.jsonl", "w") as f:
        for l in CODES:
            for k, kd in enumerate(kinds):
                f.write(json.dumps({"id": f"{l}-p{k}", "lang": l, "kind": kd}) + "\n")
    level = {"gemma4-bf16": 0, "gemma4-gguf-bf16": 0.0001, "gemma4-nvidia-nvfp4": 0.05,
             "gemma4-nvidia-nvfp4@kvbf16": 0.04, "gemma4-redhat-nvfp4": 0.15, "gemma4-redhat-nvfp4@w4a16": 0.09,
             "gemma4-redhat-nvfp4-dqfused": 0.06, "gemma4-redhat-nvfp4-dq": 0.06, "gemma4-unsloth-udq4km": 0.01}
    rng = np.random.default_rng(3)
    base = {(l, k, j): -np.abs(rng.normal(1.0, 0.3, 20)) for l in CODES for k in range(6) for j in range(2)}
    # reference documents with a realistic position profile (context helps), so the BF16 file passes refchat.RULE
    prof = 1.0 + 2.5 * np.exp(-np.arange(30) / 12)
    refdoc = {(l, k): -(prof + np.abs(rng.normal(0, 0.05, 30))) for l in CODES for k in range(3)}
    for v, lev in level.items():
        rows, rrows = [], []
        for l in CODES:
            for k in range(6):
                for j in range(2):
                    mult = 1.0 if l == "en" else 1.2
                    if l in ("zu", "is") and kinds[k] == "instruct":
                        mult *= 2
                    noise = np.random.default_rng(h(v, l, k, j)).normal(0, 0.002, 20) if lev else 0
                    lp = base[(l, k, j)] - lev * mult + noise
                    rows.append({"id": f"{l}-p{k}#s{j}", "lang": l, "set": "own", "n_tok": 20, "chars": 0,
                                 "logprobs": lp.tolist(), "top1": [True] * 20})
            for k in range(3):
                lp = refdoc[(l, k)] - 2 * lev
                rrows.append({"id": f"{l}-ref-{k}", "lang": l, "set": "ref", "n_tok": 30, "chars": 100,
                              "logprobs": lp.tolist(), "top1": [bool(i % 2) for i in range(30)]})
        own_only = "@" in v or v.endswith("-dq") or v.endswith("-dqfused")
        write_score(root / v, rows + ([] if own_only else [dict(r, logprobs=(np.array(r["logprobs"]) - 5).tolist())
                                                           for r in rrows]))
        write_score(root / v, rrows, "score_refbos.parquet")
    return level


def test_pooled():
    with tempfile.TemporaryDirectory() as t:
        root, data = Path(t) / "results", Path(t) / "data"
        level = synth_pooled(root, data)
        P = analyze.pooled(root, "gemma4", data)
        V = P["variants"]
        r = V["gemma4-redhat-nvfp4"]
        check("pooled: KL en = level", abs(r["kl_en"] - 0.15) < 1e-3, r["kl_en"])
        # non-en mean: (27 x 1.2 + zu, is with instruct x2 on half the prompts) - just check the geo-gap ordering
        check("pooled: geo-gap > 1.2 (non-English 1.2x, zu/is more)", r["geo_gap"][0] > 1.2, r["geo_gap"])
        check("pooled: core gap without translation = 1.2", abs(r["core_median_gap_no_translation"] - 1.2) < 0.01,
              r["core_median_gap_no_translation"])
        check("pooled: GGUF quant compared with the BF16 GGUF", V["gemma4-unsloth-udq4km"]["ref"] == "gemma4-gguf-bf16")
        check("pooled: engine control row has no gap", V["gemma4-gguf-bf16"]["reference_row"]
              and "geo_gap" not in V["gemma4-gguf-bf16"])
        C = {(c["a"], c["b"]): c for c in P["contrasts"]}
        c = C[("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4")]
        check("pooled: DiD of proportional variants = 1", abs(c["did"][0] - 1) < 0.02, c["did"])
        check("pooled: ratio_en = 3", abs(c["ratio_en"][0] - 3) < 0.05, c["ratio_en"])
        check("pooled: KV contrast present", ("gemma4-nvidia-nvfp4", "gemma4-nvidia-nvfp4@kvbf16") in C)
        check("pooled: contrast with a missing side skipped",
              not any("gemma4-redhat-fp8" in k for k in C))
        D = {d["variant"]: d for d in P["decomposition"]}
        check("pooled: decomposition rows", list(D) == analyze.DECOMP["gemma4"], list(D))
        check("pooled: w4a16 / W4A4 = 0.6", abs(D["gemma4-redhat-nvfp4@w4a16"]["en_ratio_to_w4a4"][0] - 0.6) < 0.01)
        tl = r["tail"]
        check("pooled: tail zu/is ranks 1-2 and over core = 2", sorted([tl["zu_rank"], tl["is_rank"]]) == [1, 2]
              and abs(tl["zu_over_core"] - 2) < 0.05, tl)
        rt = P["ref_text"]
        nll = rt["bf16"]["gemma4-bf16"]["nll_per_token"]
        check("pooled: BOS-corrected BF16 NLL reported (~2 nats/token in the fixture)", 1.8 < nll < 2.2, nll)
        x = rt["variants"]["gemma4-redhat-nvfp4"]
        check("pooled: ref-text ΔNLL from score_refbos (2 x level per token)", x["dnll_rel_en"] > 0 and x["docs"] == 90,
              x)
        md = analyze.render_pooled(P)
        check("pooled: render has all sections", all(s in md for s in (
            "## Checkpoints", "## Paired contrasts", "## RedHat NVFP4", "## Tail within one prompt kind",
            "## Reference text, BOS-corrected")) and "nan" not in md)
        # per-variant tables: ref text from score_refbos on both sides; never run 1's for gemma4
        per, meta = analyze.analyze(root, "gemma4-bf16", "gemma4-redhat-nvfp4")
        check("tables: ref text source = score_refbos", meta["ref_text_source"] == "score_refbos.parquet")
        check("tables: ΔNLL% from BOS-corrected docs (not the run-1 rows offset by -5)",
              0 < per["en"]["dnll_rel"][0] < 20, per["en"]["dnll_rel"])
        (root / "gemma4-redhat-nvfp4" / "score_refbos.parquet").unlink()
        _, meta = analyze.analyze(root, "gemma4-bf16", "gemma4-redhat-nvfp4")
        check("tables: one side without score_refbos -> no ref text (gemma4 run-1 docs never used)",
              meta["ref_text_source"] is None)
        per, meta = analyze.analyze(root, "gemma4-bf16", "gemma4-gguf-bf16")
        check("tables: engine control has no gap", "gap" not in per["de"] and meta["reference_row"])
        # regenerated samples: a variant scored on other samples pairs with <base>-bf16@regen, not run 1's
        reg = pd.read_parquet(root / "gemma4-bf16" / "score.parquet")
        reg = reg[reg.set == "own"].copy()
        reg["logprobs"] = [list(x) + [-1.0] for x in reg.logprobs]
        reg["top1"] = [list(x) + [True] for x in reg.top1]
        write_score(root / "gemma4-bf16@regen", reg.to_dict("records"))
        reg2 = reg.copy()
        reg2["logprobs"] = [list(np.array(x) - 0.02) for x in reg.logprobs]
        write_score(root / "gemma4-nvidia-nvfp4@regen", reg2.to_dict("records"))
        P = analyze.pooled(root, "gemma4", data)
        v = P["variants"]["gemma4-nvidia-nvfp4@regen"]
        check("regen: paired with gemma4-bf16@regen", v["ref"] == "gemma4-bf16@regen" and abs(v["kl_en"] - 0.02) < 1e-3,
              (v["ref"], v["kl_en"]))
        check("regen: run-1 variants still paired with gemma4-bf16",
              P["variants"]["gemma4-redhat-nvfp4"]["ref"] == "gemma4-bf16")


def test_variants():
    check("tag: split", VS.split_name("qwen38-radixark-nvfp4@kvbf16") == ("qwen38-radixark-nvfp4", "kvbf16"))
    check("tag: kvbf16 kwargs", VS.info("gemma4-nvidia-nvfp4@kvbf16")["vllm_kwargs"] == {"kv_cache_dtype": "bfloat16"})
    check("tag: w4a16 kwargs", VS.info("gemma4-redhat-nvfp4@w4a16")["vllm_kwargs"]
          == {"linear_backend": "marlin", "moe_backend": "marlin"})
    check("tag: untagged has no kwargs", VS.info("gemma4-redhat-nvfp4")["vllm_kwargs"] == {})
    check("derived: dq is a gemma4 vLLM variant", VS.info("gemma4-redhat-nvfp4-dq")["base"] == "gemma4")
    for bad in ("qwen38-radixark-nvfp4@fp8kv", "nonexistent@kvbf16"):
        try:
            VS.split_name(bad)
            check(f"tag: {bad} rejected", False)
        except ValueError:
            check(f"tag: {bad} rejected", True)
    check("tagged() round trip", VS.tagged("gemma4-bf16", "regen") == "gemma4-bf16@regen")
    check("is_reference", VS.is_reference("gemma4-gguf-bf16") and VS.is_reference("qwen38-bf16@regen")
          and not VS.is_reference("gemma4-redhat-nvfp4-dq"))
    check("DERIVED not in VARIANTS (run_audit.sh unaffected)", not set(VS.DERIVED) & set(VS.VARIANTS))


def test_lid_and_finish():
    check("LID: hi anp_Deva accepted", lid.in_language("anp_Deva", "hi"))
    check("LID: zu ssw/nde accepted", lid.in_language("ssw_Latn", "zu") and lid.in_language("nde_Latn", "zu"))
    check("LID: zu xho_Latn NOT accepted (real Xhosa replies)", not lid.in_language("xho_Latn", "zu"))
    check("LID: legacy rule unchanged", not lid.in_language("anp_Deva", "hi", siblings=False)
          and lid.in_language("hin_Deva", "hi", siblings=False))
    check("LID: English reply to a Russian prompt stays a miss", not lid.in_language("eng_Latn", "ru"))
    check("finish: stop_type eos", finish_reason({"stop_type": "eos", "tokens_predicted": 10}, 768) == "stop")
    check("finish: stop_type limit", finish_reason({"stop_type": "limit", "tokens_predicted": 768}, 768) == "length")
    check("finish: stop_type word", finish_reason({"stop_type": "word"}, 768) == "stop")
    check("finish: old stopped_eos", finish_reason({"stopped_eos": True}, 768) == "stop")
    check("finish: no field, by length", finish_reason({"tokens_predicted": 768}, 768) == "length"
          and finish_reason({"tokens_predicted": 5}, 768) == "stop")


def test_fidelity_v2():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        for name, labels in (("ref", ["hin_Deva", "anp_Deva", "hin_Deva", "eng_Latn"]),
                             ("var", ["anp_Deva", "hin_Deva", "eng_Latn", "eng_Latn"])):
            (root / name).mkdir()
            pd.DataFrame({"id": [f"hi-{i}" for i in range(4)], "lang": "hi", "kind": "instruct", "n_tok": 10,
                          "lid": labels, "lid_prob": 0.9, "lid_det": True,
                          "lid_ok": [lid.in_language(x, "hi", False) for x in labels]}).to_parquet(
                root / name / "fidelity_lid.parquet")
        f = analyze.fidelity_metrics_v2(root / "ref", root / "var")["hi"]
        check("fidelity v2: siblings accepted (ref 75%, var 50%)", (f["fid_ref"], f["fid_var"]) == (75.0, 50.0), f)
        check("fidelity v2: paired difference -25 pts", f["fid_diff"][0] == -25.0, f["fid_diff"])


def test_chain_helpers():
    fc = [sys.executable, str(HERE / "followup_checks.py")]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        work, res = t / "work", t / "res"
        work.mkdir()
        samples = [{"id": f"en-p{k}#s{j}", "lang": "en", "kind": "chat", "prompt_len": 5,
                    "ids": list(range(5 + 3 + k)), "finish": "stop"} for k in range(3) for j in range(2)]
        (work / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in samples))
        write_score(res, [{"id": r["id"], "lang": "en", "set": "own", "n_tok": 3 + k, "chars": 0,
                           "logprobs": [-1.0] * (len(r["ids"]) - 5), "top1": [True] * (len(r["ids"]) - 5)}
                          for k, r in enumerate(samples)])
        ok = subprocess.run(fc + ["samples", "--work", str(work), "--ref-score", str(res / "score.parquet")],
                            capture_output=True, text=True)
        check("chain: samples check passes on matching samples", ok.returncode == 0, ok.stdout.strip())
        samples[0]["ids"].append(9)
        (work / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in samples))
        bad = subprocess.run(fc + ["samples", "--work", str(work), "--ref-score", str(res / "score.parquet")],
                             capture_output=True, text=True)
        check("chain: samples check fails on a changed sample", bad.returncode == 2, bad.stdout.strip())
        (work / "samples.jsonl").unlink()
        miss = subprocess.run(fc + ["samples", "--work", str(work), "--ref-score", str(res / "score.parquet")],
                              capture_output=True, text=True)
        check("chain: samples check exit 3 when missing", miss.returncode == 3)
        # regen
        new = pd.read_parquet(res / "score.parquet")
        write_score(t / "new", new.to_dict("records"))
        r = subprocess.run(fc + ["regen", "--ref-score", str(res / "score.parquet"), "--new-score",
                                 str(t / "new" / "score.parquet"), "--out", str(t / "rv.json")], capture_output=True,
                           text=True)
        check("chain: regen identical -> exit 0", r.returncode == 0, r.stdout.strip())
        recs = new.to_dict("records")
        recs[0]["logprobs"] = [-5.0] * len(recs[0]["logprobs"])
        write_score(t / "new", recs)
        r = subprocess.run(fc + ["regen", "--ref-score", str(res / "score.parquet"), "--new-score",
                                 str(t / "new" / "score.parquet"), "--out", str(t / "rv.json")], capture_output=True,
                           text=True)
        check("chain: regen with one different sample -> exit 2", r.returncode == 2
              and json.loads((t / "rv.json").read_text())["identical"] == 5)
        # refbos
        (work / "ref.jsonl").write_text(json.dumps({"id": "d1", "ids": [7, 8]}) + "\n")
        (work / "ref_bos.jsonl").write_text(json.dumps({"id": "d1", "ids": [2, 7, 8]}) + "\n")
        r = subprocess.run(fc + ["refbos", "--work", str(work), "--prefix", "[2]"], capture_output=True, text=True)
        check("chain: refbos = [2] + run-1 ids", r.returncode == 0, r.stdout.strip())
        (work / "ref_bos.jsonl").write_text(json.dumps({"id": "d1", "ids": [2, 7, 9]}) + "\n")
        r = subprocess.run(fc + ["refbos", "--work", str(work), "--prefix", "[2]"], capture_output=True, text=True)
        check("chain: refbos body mismatch fails", r.returncode == 2)
        # vLLM log rules, on lines copied from the run-1 log (qb.log 463, 473, 502, 512) and synthetic follow-ups
        fp8 = ("(MainProcess pid=1) INFO [cache.py:519] Using fp8_e4m3 data type to store kv cache. It reduces\n"
               "(EngineCore pid=2) INFO [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='R', "
               "quantization=modelopt_mixed, enforce_eager=False, kv_cache_dtype=fp8_e4m3, device_config=cuda\n"
               "WARNING [kv_cache.py:158] Using KV cache scaling factor 1.0 for fp8_e4m3.\n")
        bf = ("(EngineCore pid=2) INFO [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='R', "
              "quantization=modelopt_mixed, enforce_eager=False, kv_cache_dtype=bfloat16, device_config=cuda\n"
              "INFO [flashinfer.py:1110] FlashInfer resolved query dtypes: prefill=torch.bfloat16, "
              "kv_cache_dtype=torch.bfloat16, arch=sm120\n")
        mar = ("WARNING Your GPU does not have native support for FP4 computation but FP4 quantization is being used. "
               "Weight-only FP4 compression will be used leveraging the Marlin kernel.\n"
               "INFO Using MARLIN NvFp4 MoE backend.\n")
        cut = "INFO [nvfp4.py:304] Using FLASHINFER_CUTLASS NvFp4 MoE backend out of potential backends: [...]\n"
        dq = ("INFO [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='dq/x', "
              "dtype=torch.bfloat16, quantization=None, enforce_eager=False, kv_cache_dtype=auto\n")
        for nm, kind, txt, want in (("fp8 log", "kvbf16", fp8, 2), ("bf16 log", "kvbf16", bf, 0),
                                    ("marlin", "w4a16", mar, 0), ("marlin+cutlass moe", "w4a16", mar + cut, 2),
                                    ("dq bf16", "bf16model", dq, 0), ("dq but nvfp4", "bf16model", dq + cut, 2)):
            (t / "u.log").write_text(txt)
            r = subprocess.run(fc + ["log", "--log", str(t / "u.log"), "--kind", kind], capture_output=True, text=True)
            check(f"chain: log rule {kind} on {nm} -> {want}", r.returncode == want, r.stdout.strip())


def test_qb_helpers():
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        (w / "ref.jsonl").write_text(json.dumps({"id": "r", "lang": "en", "ids": [5, 6, 7]}) + "\n")
        (w / "ref_bos.jsonl").write_text(json.dumps({"id": "r", "lang": "en", "ids": [2, 5, 6, 7]}) + "\n")
        (w / "samples.jsonl").write_text(json.dumps({"id": "s#s0", "lang": "en", "prompt_len": 2,
                                                     "ids": [1, 2, 3, 4]}) + "\n")
        check("score_seqs: own only", [s["set"] for s in score_seqs(w, ("own",))] == ["own"])
        rb = score_seqs(w, ("ref",), "ref_bos.jsonl")
        check("score_seqs: ref_bos scored from position 1 = first text token", rb[0]["ids"][rb[0]["start"]] == 5)
        out = w / "o"
        out.mkdir()
        (out / "meta.json").write_text(json.dumps({"name": "x", "timing": {"score": 1.0, "mc": 2.0}}))
        update_meta(out, {"name": "x", "timing": {"score_refbos": 3.0}, "args": {}}, w, own_scored=False)
        m = json.loads((out / "meta.json").read_text())
        check("meta: timings merged, no sample hash without own scoring",
              m["timing"] == {"score": 1.0, "mc": 2.0, "score_refbos": 3.0} and "own_samples_sha1" not in m
              and len(m["runs"]) == 1)
        update_meta(out, {"name": "x", "timing": {"score": 4.0}, "args": {}}, w, own_scored=True)
        m = json.loads((out / "meta.json").read_text())
        check("meta: sample hash recorded when own scored", len(m.get("own_samples_sha1", "")) == 40
              and len(m["runs"]) == 2)


# ------------------------------------------------------------------------------------------------ NVFP4 dequant
def nvfp4_quantize(w):
    """Reference NVFP4 quantizer (compressed-tensors semantics): global scale gs = 448*6/amax, block scale
    s = fp8(amax_block/6 * gs), q = nearest E2M1 of w*gs/s; w ~ q * s / gs. Returns packed, scale (fp8), gs."""
    import torch
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    gs = 448.0 * 6.0 / float(w.abs().max())
    blocks = w.float().reshape(w.shape[0], -1, 16)
    s = (blocks.abs().amax(-1) / 6.0 * gs).clamp(min=2 ** -9).to(torch.float8_e4m3fn)
    x = blocks / (s.float()[..., None] / gs)
    idx = (x.abs()[..., None] - lut).abs().argmin(-1)
    nib = (idx | (torch.signbit(x).long() << 3)).reshape(w.shape[0], -1)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
    return packed, s, gs


def test_dequant():
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as e:
        skip("dequant", f"torch/safetensors missing ({e})")
        return
    import dequant_redhat as DQ
    packed = torch.tensor([[0x21, 0xF9]], dtype=torch.uint8)    # nibbles: 1, 2, 9 (-0.5), 15 (-6)
    scale = torch.tensor([[2.0]], dtype=torch.float8_e4m3fn).repeat(1, 1)
    w = DQ.manual_dequant(torch.cat([packed] * 4, 1), scale, 4.0, torch.float32)
    check("dequant: hand case low nibble first, sign bit, scale/gs", w[0, :4].tolist() == [0.25, 0.5, -0.25, -3.0],
          w[0, :4].tolist())
    groups = DQ.fused_groups(["m.layers.0.self_attn.q_proj", "m.layers.0.self_attn.k_proj", "m.layers.0.self_attn.o_proj",
                              "m.layers.0.experts.3.gate_proj", "m.layers.0.experts.3.up_proj",
                              "m.layers.0.experts.3.down_proj"])
    gs = {"m.layers.0.self_attn.q_proj": 100.0, "m.layers.0.self_attn.k_proj": 200.0,
          "m.layers.0.self_attn.o_proj": 50.0, "m.layers.0.experts.3.gate_proj": 30.0,
          "m.layers.0.experts.3.up_proj": 60.0, "m.layers.0.experts.3.down_proj": 70.0}
    f = DQ.effective_scales(groups, gs, "vllm_fused")
    check("fused rule: qkv (k_eq_v, no v) use max(q, k)", f["m.layers.0.self_attn.q_proj"] == 200.0
          and f["m.layers.0.self_attn.k_proj"] == 200.0)
    check("fused rule: expert up uses gate's scale, down its own", f["m.layers.0.experts.3.up_proj"] == 30.0
          and f["m.layers.0.experts.3.down_proj"] == 70.0 and f["m.layers.0.self_attn.o_proj"] == 50.0)
    check("exact rule: own scales", DQ.effective_scales(groups, gs, "exact") == gs)
    # tiny fake checkpoints in both layouts, end to end on CPU
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        src, ref, out = t / "src", t / "ref", t / "out"
        src.mkdir(); ref.mkdir()
        g = torch.Generator().manual_seed(0)
        H, I, E, L = 32, 16, 2, "model.language_model.layers.0"
        bf = {f"{L}.self_attn.q_proj.weight": torch.randn(64, H, generator=g),
              f"{L}.self_attn.k_proj.weight": torch.randn(32, H, generator=g) * 3,   # different global scale
              f"{L}.self_attn.o_proj.weight": torch.randn(H, 64, generator=g),
              f"{L}.mlp.gate_proj.weight": torch.randn(48, H, generator=g),
              f"{L}.mlp.up_proj.weight": torch.randn(48, H, generator=g),
              f"{L}.mlp.down_proj.weight": torch.randn(H, 48, generator=g),
              f"{L}.experts.gate_up_proj": torch.randn(E, 2 * I, H, generator=g),
              f"{L}.experts.down_proj": torch.randn(E, H, I, generator=g),
              f"{L}.input_layernorm.weight": torch.randn(H, generator=g),
              "model.language_model.embed_tokens.weight": torch.randn(10, H, generator=g)}
        bf = {k: v.to(torch.bfloat16) for k, v in bf.items()}
        save_file(dict(list(bf.items())[:5]), str(ref / "model-00001-of-00002.safetensors"))
        save_file(dict(list(bf.items())[5:]), str(ref / "model-00002-of-00002.safetensors"))
        (ref / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
            k: ("model-00001-of-00002.safetensors" if i < 5 else "model-00002-of-00002.safetensors")
            for i, k in enumerate(bf)}}))
        (ref / "config.json").write_text(json.dumps({"architectures": ["Gemma4ForConditionalGeneration"]}))
        (ref / "tokenizer_config.json").write_text("{}")
        q = {}

        def put(prefix, w):
            p, s, gsc = nvfp4_quantize(w)
            q.update({f"{prefix}.weight_packed": p, f"{prefix}.weight_scale": s,
                      f"{prefix}.weight_global_scale": torch.tensor([gsc], dtype=torch.float32),
                      f"{prefix}.input_global_scale": torch.tensor([1.0], dtype=torch.float32)})
        for k, w in bf.items():
            if k.endswith("_proj.weight"):
                put(k[: -len(".weight")], w)
        for e in range(E):
            put(f"{L}.experts.{e}.gate_proj", bf[f"{L}.experts.gate_up_proj"][e, :I])
            put(f"{L}.experts.{e}.up_proj", bf[f"{L}.experts.gate_up_proj"][e, I:] * 4)   # mismatched w1/w3 scales
            put(f"{L}.experts.{e}.down_proj", bf[f"{L}.experts.down_proj"][e])
        bf2 = dict(bf)
        bf2[f"{L}.experts.gate_up_proj"] = bf[f"{L}.experts.gate_up_proj"].clone()
        bf2[f"{L}.experts.gate_up_proj"][:, I:] *= 4
        save_file(dict(list(bf2.items())[:5]), str(ref / "model-00001-of-00002.safetensors"))
        save_file(dict(list(bf2.items())[5:]), str(ref / "model-00002-of-00002.safetensors"))
        q[f"{L}.input_layernorm.weight"] = bf[f"{L}.input_layernorm.weight"]
        q["model.language_model.embed_tokens.weight"] = bf["model.language_model.embed_tokens.weight"]
        save_file(q, str(src / "model.safetensors"))
        r = subprocess.run([sys.executable, str(HERE / "dequant_redhat.py"), "--src", str(src), "--ref", str(ref),
                            "--out-root", str(out), "--device", "cpu"], capture_output=True, text=True)
        check("dequant: end-to-end exit 0", r.returncode == 0, (r.stdout + r.stderr)[-600:])
        if r.returncode:
            return
        rep = json.loads((out / "dequant_report.json").read_text())
        check("dequant: expert order detected gate,up", tuple(rep["expert_gate_up_order"]["chosen"]) == ("gate", "up"))
        med = rep["median_rel_err_first_rule"]
        check("dequant: exact rule reproduces BF16 to FP4 precision", 0.02 < med < 0.2, med)
        fm = rep["fused_scale_mismatch"]
        check("dequant: mismatched fused scales reported (qkv, experts.w13)",
              fm["qkv_proj"]["mismatched"] == 1 and fm["experts.w13"]["mismatched"] == E, fm)
        from safetensors.torch import load_file
        a = {**load_file(str(out / "gemma4-redhat-nvfp4-dq" / "model-00001-of-00002.safetensors")),
             **load_file(str(out / "gemma4-redhat-nvfp4-dq" / "model-00002-of-00002.safetensors"))}
        b = {**load_file(str(out / "gemma4-redhat-nvfp4-dqfused" / "model-00001-of-00002.safetensors")),
             **load_file(str(out / "gemma4-redhat-nvfp4-dqfused" / "model-00002-of-00002.safetensors"))}
        check("dequant: same names and shapes as the BF16 checkpoint",
              {k: list(v.shape) for k, v in a.items()} == {k: list(v.shape) for k, v in bf2.items()})
        check("dequant: unquantized tensors copied exactly", torch.equal(a[f"{L}.input_layernorm.weight"],
                                                                         bf[f"{L}.input_layernorm.weight"]))
        gq = float(q[f"{L}.self_attn.q_proj.weight_global_scale"]); gk = float(q[f"{L}.self_attn.k_proj.weight_global_scale"])
        for x, gx in (("q", gq), ("k", gk)):
            ratio = float(b[f"{L}.self_attn.{x}_proj.weight"].float().norm()
                          / a[f"{L}.self_attn.{x}_proj.weight"].float().norm())
            check(f"dequant: fused rule scales {x}_proj by gs_{x} / max(gs_q, gs_k)",
                  abs(ratio - gx / max(gq, gk)) < 1e-2, (ratio, gx / max(gq, gk)))
        check("dequant: the fixture's k really is mis-scaled (gs_k / gs_q ~ 1/3)", 0.2 < gk / gq < 0.5, gk / gq)
        up_a = a[f"{L}.experts.gate_up_proj"][0, I:].float().norm()
        up_b = b[f"{L}.experts.gate_up_proj"][0, I:].float().norm()
        want = float(q[f"{L}.experts.0.up_proj.weight_global_scale"]) / float(q[f"{L}.experts.0.gate_proj.weight_global_scale"])
        check("dequant: fused rule scales expert up by gs_up / gs_gate (up 4x larger -> ~1/4 here)",
              abs(float(up_b / up_a) - want) < 1e-2 and 0.15 < want < 0.4, (float(up_b / up_a), want))
        check("dequant: config/tokenizer copied, no quantization_config",
              (out / "gemma4-redhat-nvfp4-dq" / "tokenizer_config.json").exists()
              and "quantization_config" not in json.loads((out / "gemma4-redhat-nvfp4-dq" / "config.json").read_text()))
        try:
            import compressed_tensors  # noqa: F401
            check("dequant: compressed-tensors agrees with local implementation",
                  rep.get("ct_vs_local_max_rel_diff", 1) < 1e-3, rep.get("ct_vs_local_max_rel_diff"))
        except ImportError:
            skip("dequant: compressed-tensors cross-check", "compressed_tensors not installed (it is installed with vLLM)")


def header_fixture():
    fx = json.loads((HERE / "fixtures" / "redhat_gemma4_nvfp4_header.json").read_text())

    def expand(pats, experts=128):
        out = {}
        for p, d in pats.items():
            layers = d["layers"] or [None]
            for L in layers:
                if "{E}" in p:
                    for e in range(experts):
                        out[p.replace("{L}", str(L)).replace("{E}", str(e))] = d
                else:
                    out[p.replace("{L}", str(L))] = d
        return out
    return fx, expand(fx["patterns"]), expand(fx["google_bf16"]["patterns"])


def test_dequant_real_names():
    """dequant_redhat.py against the real tensor names of RedHatAI/gemma-4-26B-A4B-it-NVFP4@5557756 and
    google/gemma-4-26B-A4B-it@4d7ae49 (safetensors headers read over HTTP into fixtures/, no weights)."""
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as e:
        skip("dequant real names", f"torch/safetensors missing ({e})")
        return
    import dequant_redhat as DQ
    fx, rh, gg = header_fixture()
    check("fixture: header expands to the real tensor count (language model)",
          len(rh) == fx["tensors"] - fx["other_tensors"], (len(rh), fx["tensors"], fx["other_tensors"]))
    prefixes = sorted(k[: -len(".weight_packed")] for k in rh if k.endswith(".weight_packed"))
    groups = DQ.fused_groups(prefixes)
    covered = {p for _, m, _ in groups for p in m}
    kinds = {}
    for k, m, _ in groups:
        kinds[k] = kinds.get(k, 0) + 1
    check("real names: every quantized module is covered by fused_groups", covered == set(prefixes) and len(prefixes) == 11725,
          len(prefixes))
    check("real names: 30 qkv (5 without v_proj), 30 gate_up, 30 o, 30 down, 3840 expert w13 and w2",
          kinds == {"qkv_proj": 30, "gate_up_proj": 30, "o_proj": 30, "down_proj": 30, "experts.w13": 3840,
                    "experts.w2": 3840}
          and sum(len(m) == 2 for k, m, _ in groups if k == "qkv_proj") == 5, kinds)
    check("real names: every module has weight_scale, weight_global_scale, input_global_scale",
          all(f"{p}.{s}" in rh for p in prefixes for s in ("weight_scale", "weight_global_scale", "input_global_scale")))
    direct = [p + ".weight" for p in prefixes if not DQ.EXPERT.match(p)]
    check("real names: each non-expert module has a google BF16 tensor of the unpacked shape",
          all(n in gg and gg[n]["shape"] == [rh[n[:-7] + ".weight_packed"]["shape"][0],
                                             2 * rh[n[:-7] + ".weight_packed"]["shape"][1]] for n in direct), len(direct))
    gu = gg["model.language_model.layers.0.experts.gate_up_proj"]["shape"]
    gp = rh["model.language_model.layers.0.experts.0.gate_proj.weight_packed"]["shape"]
    dp = rh["model.language_model.layers.0.experts.0.down_proj.weight_packed"]["shape"]
    check("real names: google experts.gate_up_proj [128, 2 x gate rows, 2 x packed cols], down_proj matches",
          gu == [128, 2 * gp[0], 2 * gp[1]] and gg["model.language_model.layers.0.experts.down_proj"]["shape"]
          == [128, dp[0], 2 * dp[1]], (gu, gp, dp))
    # guards
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "empty").mkdir()
        for label, d, want in (("missing directory", t / "nope", "does not exist"),
                               ("directory without safetensors", t / "empty", "no *.safetensors")):
            try:
                DQ.Src(d, "--src")
                check(f"dequant guard: {label}", False)
            except SystemExit as e:
                check(f"dequant guard: {label}", want in str(e), str(e))
        (t / "bf").mkdir()
        save_file({"model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4)},
                  str(t / "bf" / "model.safetensors"))
        (t / "bf" / "model.safetensors.index.json").write_text("{}")
        r = subprocess.run([sys.executable, str(HERE / "dequant_redhat.py"), "--src", str(t / "bf"), "--ref", str(t / "bf"),
                            "--out-root", str(t / "o"), "--device", "cpu"], capture_output=True, text=True)
        check("dequant guard: a source without *.weight_packed stops with a clear message (not IndexError)",
              r.returncode != 0 and "no quantized module" in r.stderr and "IndexError" not in r.stderr, r.stderr[-200:])
        r = subprocess.run([sys.executable, str(HERE / "dequant_redhat.py"), "--src", "", "--ref", str(t / "bf"),
                            "--out-root", str(t / "o"), "--device", "cpu"], capture_output=True, text=True)
        check("dequant guard: an empty --src (what a failed lookup in the chain produced) is caught",
              r.returncode != 0 and "IndexError" not in r.stderr and "safetensors" in r.stderr, r.stderr[-200:])
    # end to end on the real names and shapes of layers 0 (q/k/v) and 5 (k_eq_v, no v_proj), 2 experts per layer
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        src, ref, out = t / "src", t / "ref", t / "out"
        src.mkdir(); ref.mkdir()
        g = torch.Generator().manual_seed(1)
        E, bf, q = 2, {}, {}
        for L in (0, 5):
            P = f"model.language_model.layers.{L}"
            for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
                      "mlp.up_proj", "mlp.down_proj"):
                if f"{P}.{n}.weight" not in gg:
                    continue
                shp = gg[f"{P}.{n}.weight"]["shape"]
                bf[f"{P}.{n}.weight"] = (torch.randn(*shp, generator=g) * 0.02).to(torch.bfloat16)
            I2, H = gg[f"{P}.experts.gate_up_proj"]["shape"][1:]
            bf[f"{P}.experts.gate_up_proj"] = (torch.randn(E, I2, H, generator=g) * 0.02).to(torch.bfloat16)
            bf[f"{P}.experts.down_proj"] = (torch.randn(E, H, I2 // 2, generator=g) * 0.02).to(torch.bfloat16)
            bf[f"{P}.input_layernorm.weight"] = torch.randn(H, generator=g).to(torch.bfloat16)

        def put(prefix, w):
            pk, sc, gsc = nvfp4_quantize(w.float())
            q.update({f"{prefix}.weight_packed": pk, f"{prefix}.weight_scale": sc,
                      f"{prefix}.weight_global_scale": torch.tensor([gsc], dtype=torch.float32),
                      f"{prefix}.input_global_scale": torch.tensor([1.0], dtype=torch.float32)})
        for k, w in bf.items():
            if k.endswith("_proj.weight"):
                put(k[: -len(".weight")], w)
            elif ".experts." not in k:
                q[k] = w
        for L in (0, 5):
            P = f"model.language_model.layers.{L}"
            half = bf[f"{P}.experts.gate_up_proj"].shape[1] // 2
            for e in range(E):
                put(f"{P}.experts.{e}.gate_proj", bf[f"{P}.experts.gate_up_proj"][e, :half])
                put(f"{P}.experts.{e}.up_proj", bf[f"{P}.experts.gate_up_proj"][e, half:])
                put(f"{P}.experts.{e}.down_proj", bf[f"{P}.experts.down_proj"][e])
        check("e2e fixture: every source name is a real RedHat header name",
              all(re.sub(r"experts\.\d+\.", "experts.0.", k) in rh for k in q), [k for k in q if re.sub(r"experts\.\d+\.", "experts.0.", k) not in rh][:3])
        save_file(q, str(src / "model.safetensors"))
        save_file(bf, str(ref / "model-00001-of-00001.safetensors"))
        (ref / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors"
                                                                                     for k in bf}}))
        (ref / "config.json").write_text(json.dumps({"architectures": ["Gemma4ForConditionalGeneration"]}))
        r = subprocess.run([sys.executable, str(HERE / "dequant_redhat.py"), "--src", str(src), "--ref", str(ref),
                            "--out-root", str(out), "--device", "cpu"], capture_output=True, text=True)
        check("dequant e2e on real names and shapes: exit 0", r.returncode == 0, (r.stdout + r.stderr)[-500:])
        if r.returncode == 0:
            rep = json.loads((out / "dequant_report.json").read_text())
            check("dequant e2e: 14 non-expert modules + 12 expert modules, order gate/up, error at FP4 level",
                  rep["quantized_modules"] == 6 + 7 + 12 and tuple(rep["expert_gate_up_order"]["chosen"]) == ("gate", "up")
                  and 0.02 < rep["median_rel_err_first_rule"] < 0.2, (rep["quantized_modules"], rep["median_rel_err_first_rule"]))
            check("dequant e2e: k_eq_v layer 5 forms a 2-member qkv group",
                  rep["fused_scale_mismatch"]["qkv_proj"]["groups"] == 2)


# --------------------------------------------------------------------------- follow-up 2: chat-wrapped reference text
import refchat as RC  # noqa: E402

PROFILES = {   # NLL per document-position bucket (0-4, 4-16, 16-64, 64+), from the run-1 / follow-up logs
    "qwen_raw": (4.48, 3.27, 2.63, 2.22), "gemma_bos": (15.71, 10.85, 10.76, 10.16),
    "gemma_raw": (15.69, 12.91, 8.51, 5.96), "rising": (3.0, 2.5, 2.2, 2.6), "good": (3.6, 2.6, 2.0, 1.7)}


def profile_lp(prof, n=200, first_pos=0, shift=0.0):
    return [-(prof[RC.bucket_of(p)] + shift) for p in range(first_pos, n)]


def gemma_qwen_tokenizers():
    if os.environ.get("QB_TEST_REAL_TOK", "1") == "0":
        return None, None, "QB_TEST_REAL_TOK=0"
    try:
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        from transformers import AutoTokenizer
        g = AutoTokenizer.from_pretrained(VS.BASES["gemma4"]["model"], revision=VS.BASES["gemma4"]["revision"])
        q = AutoTokenizer.from_pretrained(VS.BASES["qwen38"]["model"], revision=VS.BASES["qwen38"]["revision"])
        return g, q, None
    except Exception as e:  # noqa: BLE001
        return None, None, f"tokenizers unavailable ({type(e).__name__})"


def test_refchat_rule():
    st = lambda prof, p0=0: RC.position_stats([("en", profile_lp(prof, first_pos=p0), p0, [True] * (200 - p0))] * 3)
    ok, why = RC.rule(st(PROFILES["qwen_raw"], 1))
    check("rule: Qwen3.8 BF16 raw profile passes (2.3 nats, late/early 0.7)", ok, why)
    ok, why = RC.rule(st(PROFILES["gemma_bos"]))
    check("rule: Gemma <bos>+raw profile fails on NLL and on context use", not ok and len(why["fails"]) == 2
          and why["late_over_early"] > 0.9, why)
    ok, why = RC.rule(st(PROFILES["gemma_raw"], 1))
    check("rule: Gemma raw (run 1) fails on NLL only", not ok and len(why["fails"]) == 1 and "NLL" in why["fails"][0],
          why)
    ok, why = RC.rule(st(PROFILES["rising"]))
    check("rule: a rising late bucket fails the monotonicity clause", not ok and any("bucket 64-" in w for w in why["fails"]),
          why)
    hand = lambda nll, late: {"nll": nll, "early_4_16": 4.0, "late_16_plus": late,
                              "buckets": [{"range": r, "nll": x, "n": 100} for r, x in (("0-4", 6), ("4-16", 4.0),
                                                                                         ("16-64", 3.6), ("64-", 3.2))]}
    check("rule: boundaries inclusive (NLL 4.5, late/early 0.85 pass; 4.5001 or 0.8501 fail)",
          RC.rule(hand(4.5, 3.4))[0] and not RC.rule(hand(4.5001, 3.4))[0] and not RC.rule(hand(4.5, 3.4004))[0])
    check("rule: a bucket rising by 0.10 passes, by 0.11 fails",
          RC.rule({**hand(3, 3), "buckets": [{"range": "a", "nll": 3.0, "n": 60}, {"range": "b", "nll": 3.1, "n": 60}]})[0]
          and not RC.rule({**hand(3, 3), "buckets": [{"range": "a", "nll": 3.0, "n": 60},
                                                     {"range": "b", "nll": 3.11, "n": 60}]})[0])
    check("rule: buckets with < 50 tokens are ignored by the monotonicity clause",
          RC.rule({**hand(3, 3), "buckets": [{"range": "a", "nll": 3.0, "n": 60}, {"range": "b", "nll": 9.0, "n": 49}]})[0])
    s2 = RC.position_stats([("en", [np.nan] + [-1.0] * 99, 0, [False] + [True] * 99)])
    check("stats: NaN log-probs counted and excluded", s2["nan_tokens"] == 1 and s2["tokens"] == 99 and s2["nll"] == 1.0
          and s2["top1"] == 1.0)
    s3 = RC.position_stats([("de", profile_lp(PROFILES["good"], 30, 1), 1)])
    check("stats: first_pos shifts positions (raw format scores from token 1)",
          s3["buckets"][0]["n"] == 3 and s3["buckets"][2]["n"] == 14, s3["buckets"])


def test_refchat_formats():
    pre, _, ds = RC.prefix(FakeTok(2, False, 2), "raw")
    check("format raw: no prefix, first token unscored", pre == [] and ds == 1)
    w = RC.wrap([2, 105, 7], [11, 12, 13], 0)
    check("wrap: prefix + run-1 ids, scoring starts at the first document token",
          w["ids"] == [2, 105, 7, 11, 12, 13] and w["start"] == 3 and w["ids"][w["doc_offset"]:] == [11, 12, 13])
    check("wrap raw: start at document token 1", RC.wrap([], [11, 12], 1)["start"] == 1)
    g, q, why = gemma_qwen_tokenizers()
    if g is None:
        skip("refchat real tokenizers", why)
        return
    want = [2, 105, 2364, 107, 6974, 496, 2822, 1816, 236761, 106, 107, 105, 4368, 107, 100, 45518, 107, 101]
    pre, text, _ = RC.prefix(g, "reply")
    check("Gemma reply prefix = the generation prompt of the own samples (prepare.chat_ids)",
          pre == want and pre == prepare.chat_ids(g, RC.NEUTRAL_USER), text)
    check("Gemma reply prefix ends with <|channel>thought\\n<channel|> (empty thought channel, thinking off)",
          g.convert_ids_to_tokens(pre[-4:]) == ["<|channel>", "thought", "\n", "<channel|>"], g.convert_ids_to_tokens(pre[-4:]))
    pe, te, _ = RC.prefix(g, "reply_empty")
    check("Gemma empty user turn renders as <|turn>user\\n<turn|>", te.startswith("<bos><|turn>user\n<turn|>\n<|turn>model\n")
          and pe[:5] == [2, 105, 2364, 107, 106], te)
    pq, tq, _ = RC.prefix(g, "quoted")
    check("Gemma quoted prefix = <bos><|turn>user\\n + quote prefix (document inside the user turn)",
          tq == "<bos><|turn>user\n" + RC.QUOTE_PREFIX and pq[:4] == [2, 105, 2364, 107], tq)
    ph, th, _ = RC.prefix(g, "reply_hist")
    check("Gemma history-form model turn has no thought channel", th.endswith("<|turn>model\n") and 100 not in ph, th)
    for f in RC.ORDER:
        pre, text, _ = RC.prefix(q, f)
        check(f"Qwen3.8 renders {f} from its own template", pre and pre[0] == 248045, text[:60])
    try:
        RC.prefix(q, "bos")
        check("Qwen3.8 has no bos format", False)
    except ValueError:
        check("Qwen3.8 has no bos format", True)
    rows = [json.loads(l) for l in (HERE / "data" / "ref_text.jsonl").open(encoding="utf-8")] \
        if (HERE / "data" / "ref_text.jsonl").exists() else []
    if not rows:
        skip("refchat boundary on the 1,800 documents", "data/ref_text.jsonl absent")
        return
    for name, tok in (("Gemma", g), ("Qwen3.8", q)):
        docs = [(tok(r["text"], add_special_tokens=False)["input_ids"], r["text"]) for r in rows]
        res = {f: RC.boundary_report(tok, f, *RC.prefix(tok, f)[:2], docs) for f in RC.ORDER}
        check(f"{name}: all 1,800 documents tokenize identically inside every wrapper (no boundary merge, no trim)",
              all(r["tokenize_differently"] == 0 and r["template_trims"] == 0 and r["docs"] == 1800 for r in res.values()),
              {f: (r["tokenize_differently"], r["template_trims"]) for f, r in res.items()})


def mini_work(tok, work, data, per_lang=2):
    """work dir with a run-1-style ref.jsonl (ids = tokenizer output, as prepare.py wrote them) for a document subset."""
    rows = [json.loads(l) for l in (HERE / "data" / "ref_text.jsonl").open(encoding="utf-8")]
    seen, keep = {}, []
    for r in rows:
        if seen.get(r["lang"], 0) < per_lang:
            keep.append(r); seen[r["lang"]] = seen.get(r["lang"], 0) + 1
    work.mkdir(parents=True, exist_ok=True); data.mkdir(parents=True, exist_ok=True)
    (data / "ref_text.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
    (work / "ref.jsonl").write_text("".join(json.dumps({"id": r["id"], "lang": r["lang"], "doc_id": r["doc_id"],
                                                        "chars": len(r["text"]),
                                                        "ids": tok(r["text"], add_special_tokens=False)["input_ids"]})
                                            + "\n" for r in keep))
    return keep


def test_refchat_prepare_and_checks():
    fc = [sys.executable, str(HERE / "followup_checks.py")]
    g, q, why = gemma_qwen_tokenizers()
    if g is None or not (HERE / "data" / "ref_text.jsonl").exists():
        skip("refchat prepare/check", why or "data/ref_text.jsonl absent")
        return
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        work, data, res = t / "work" / "gemma4", t / "data", t / "results"
        keep = mini_work(g, work, data)
        args = ["--base", VS.BASES["gemma4"]["model"], "--revision", VS.BASES["gemma4"]["revision"], "--work", str(work),
                "--data", str(data), "--results", str(res)]
        check("refchat prepare reply: exit 0", RC.main(["prepare", *args, "--format", "reply"]) == 0)
        rc = [json.loads(l) for l in (work / "ref_chat.jsonl").open()]
        meta = json.loads((work / "ref_chat.json").read_text())
        run1 = {json.loads(l)["id"]: json.loads(l)["ids"] for l in (work / "ref.jsonl").open()}
        check("refchat prepare: 60 documents, ids = prefix + run-1 ids, start = first document token",
              len(rc) == 60 == len(keep) and all(r["ids"][r["doc_offset"]:] == run1[r["id"]] and r["start"] == r["doc_offset"]
                                                 == len(meta["prefix"]) for r in rc))
        r = subprocess.run(fc + ["refchat", "--work", str(work), "--format", "reply"], capture_output=True, text=True)
        check("check refchat: ids identical to run 1 inside the wrapper -> exit 0", r.returncode == 0, r.stdout.strip())
        r = subprocess.run(fc + ["refchat", "--work", str(work), "--format", "quoted"], capture_output=True, text=True)
        check("check refchat: wrong format -> exit 2", r.returncode == 2, r.stdout.strip())
        bad = [dict(x) for x in rc]
        bad[5]["ids"] = bad[5]["ids"][:-1] + [bad[5]["ids"][-1] + 1]
        (work / "ref_chat.jsonl").write_text("".join(json.dumps(x) + "\n" for x in bad))
        r = subprocess.run(fc + ["refchat", "--work", str(work)], capture_output=True, text=True)
        check("check refchat: one altered document id -> exit 2", r.returncode == 2 and "1 differ" in r.stdout, r.stdout.strip())
        bad = [dict(x) for x in rc]
        bad[0]["start"] += 1
        (work / "ref_chat.jsonl").write_text("".join(json.dumps(x) + "\n" for x in bad))
        r = subprocess.run(fc + ["refchat", "--work", str(work)], capture_output=True, text=True)
        check("check refchat: scoring start off by one -> exit 2", r.returncode == 2, r.stdout.strip())
        (work / "ref_chat.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rc))
        seqs = score_seqs(work, ("ref",), "ref_chat.jsonl")
        check("score_seqs: ref_chat rows keep their own start (first scored token = first document token)",
              all(s["ids"][s["start"]] == run1[s["id"]][0] for s in seqs) and len(seqs) == 60)
        check("score_seqs: ref.jsonl rows still start at 1 (run 1 unchanged)",
              {s["start"] for s in score_seqs(work, ("ref",), "ref.jsonl")} == {1})
        write_score(res / "gemma4-bf16", [{"id": "x", "lang": "en", "set": "ref", "n_tok": 1, "chars": 1,
                                           "logprobs": [-1.0], "top1": [True]}], "score_refchat.parquet")
        try:
            RC.main(["prepare", *args, "--format", "reply_empty"])
            check("refchat prepare: refuses a format switch while old-format scores exist", False)
        except SystemExit as e:
            check("refchat prepare: refuses a format switch while old-format scores exist", "refusing" in str(e), str(e)[:80])
        check("refchat prepare: same format again is a no-op", RC.main(["prepare", *args, "--format", "reply"]) == 0)
        (res / "gemma4-bf16" / "score_refchat.parquet").rename(res / "gemma4-bf16" / "score_refchat.reply.rejected.parquet")
        check("refchat prepare: switch allowed once the old scores are renamed rejected",
              RC.main(["prepare", *args, "--format", "reply_empty"]) == 0
              and json.loads((work / "ref_chat.json").read_text())["format"] == "reply_empty")
        # refchat-rule on synthetic BF16 scores built from the real wrapped rows
        for prof, want in (("good", 0), ("gemma_bos", 2)):
            write_score(res / "gemma4-bf16", [{"id": r["id"], "lang": r["lang"], "set": "ref", "n_tok": len(run1[r["id"]]),
                                               "chars": 0, "logprobs": profile_lp(PROFILES[prof], len(run1[r["id"]])),
                                               "top1": [True] * len(run1[r["id"]])} for r in rc], "score_refchat.parquet")
            r = subprocess.run(fc + ["refchat-rule", "--score", str(res / "gemma4-bf16" / "score_refchat.parquet")],
                               capture_output=True, text=True)
            check(f"check refchat-rule: {prof} profile -> exit {want}", r.returncode == want, r.stdout.strip()[-160:])
        # diagnostic: dry run with the real tokenizer builds all six formats on the same 60 documents
        import diag_gemma_ref as DG
        out = t / "diag.json"
        rcode = DG.main(["--model", "x", "--tokenizer", VS.BASES["gemma4"]["model"], "--tokenizer-revision",
                         VS.BASES["gemma4"]["revision"], "--work", str(work), "--data", str(data), "--out", str(out),
                         "--dry-run"])
        d = json.loads(out.read_text())
        check("diag dry run: 60 documents, 6 formats, Gemma bos prefix [2]", rcode == 0 and len(d["docs"]) == 60
              and set(d["prefixes"]) == set(RC.DIAG_FORMATS) and d["prefixes"]["bos"]["ids"] == [2], list(d["prefixes"]))
        sp = DG.special_ids(g)
        check("diag: control-token set holds <|turn> <turn|> <eos> <|channel> <channel|>",
              {105, 106, 1, 100, 101} <= sp and 2364 not in sp, sorted(sp)[:12])


class FakeLP:
    def __init__(self, logprob, rank):
        self.logprob, self.rank = logprob, rank


def test_diag_records():
    import diag_gemma_ref as DG
    ids = [2, 50, 60, 70]
    pl = [None,
          {50: FakeLP(math.log(0.1), 2), 106: FakeLP(math.log(0.8), 1), 51: FakeLP(math.log(0.1), 3)},
          {60: FakeLP(math.log(0.6), 1), 106: FakeLP(math.log(0.3), 2)},
          {70: FakeLP(math.log(1e-4), 25), 1: FakeLP(math.log(0.5), 1), 71: FakeLP(math.log(0.4), 2)}]
    r = DG.position_record(ids, 1, pl, {1, 2, 106}, k=20)
    check("diag record: true-token log-probs, top-1 flags",
          np.allclose(np.exp(r["lp"]), [0.1, 0.6, 1e-4]) and r["top1"] == [False, True, False])
    check("diag record: control mass within top-k, rank > k ignored",
          np.allclose(r["ctrl_mass"], [0.8, 0.3, 0.5]) and r["argmax_ctrl"] == [True, False, True]
          and np.allclose(r["coverage"], [1.0, 0.9, 0.9]))

    class T:
        def convert_ids_to_tokens(self, i):
            return f"t{i}"
    seqs = [{"lang": "en", "first_pos": 0, "ids": ids, "doc_offset": 1, "id": "d"}]
    st = DG.summarize(seqs, [r], T(), {1, 2, 106})
    renorm = np.mean([-math.log(0.1) + math.log(0.2), -math.log(0.6) + math.log(0.7), -math.log(1e-4) + math.log(0.5)])
    check("diag summary: renormalised NLL over ordinary tokens", abs(st["nll_renorm_ordinary"] - renorm) < 1e-9
          and abs(st["argmax_ctrl_share"] - 2 / 3) < 1e-9 and st["most_common_argmax"][0] == ("t106", 0.333),
          st["most_common_argmax"])


def test_analyze_refchat():
    with tempfile.TemporaryDirectory() as t:
        root, data = Path(t) / "results", Path(t) / "data"
        synth_pooled(root, data)
        # chat-wrapped scores: BF16 with a healthy profile, quants lose 3 x level per token (refbos: 2 x level)
        lev = {"gemma4-bf16": 0, "gemma4-gguf-bf16": 0.0001, "gemma4-nvidia-nvfp4": 0.05, "gemma4-redhat-nvfp4": 0.15,
               "gemma4-unsloth-udq4km": 0.01}
        for v, lv in lev.items():
            rows = [{"id": f"{l}-ref-{k}", "lang": l, "set": "ref", "n_tok": 80, "chars": 100,
                     "logprobs": profile_lp(PROFILES["good"], 80, shift=3 * lv), "top1": [bool(i % 3) for i in range(80)]}
                    for l in CODES for k in range(3)]
            write_score(root / v, rows, "score_refchat.parquet")
        (root / "refchat_decision.json").write_text(json.dumps({"verdict": "confirmed", "format": "reply_empty",
                                                                "rejected_on_full_set": ["reply"]}))
        per, meta = analyze.analyze(root, "gemma4-bf16", "gemma4-redhat-nvfp4")
        e = per["en"]
        nll_bf16 = np.mean(PROFILES["good"][0:1] * 4 + PROFILES["good"][1:2] * 12 + PROFILES["good"][2:3] * 48
                           + PROFILES["good"][3:4] * 16)
        check("analyze: refchat metrics separate from the raw/BOS ones", meta["ref_chat_source"] == "score_refchat.parquet"
              and meta["ref_text_source"] == "score_refbos.parquet" and "dnll_rel_refchat" in e and "dnll_rel" in e)
        check("analyze: ΔNLL ref-chat = 3 x level (0.45 nats/token)", abs(e["dnll_ref_refchat"][0] - 0.45) < 1e-6
              and abs(e["ref_nll_refchat"] - nll_bf16) < 1e-6, (e["dnll_ref_refchat"], e["ref_nll_refchat"]))
        check("analyze: refbos ΔNLL unchanged by the new metric (2 x level)", abs(e["dnll_ref"][0] - 0.30) < 0.01,
              e["dnll_ref"])
        md = analyze.render("gemma4-bf16", ["gemma4-redhat-nvfp4"], {"gemma4-redhat-nvfp4": per},
                            {"gemma4-redhat-nvfp4": meta})
        check("tables: ΔNLL ref-chat and Δtop-1 ref-chat columns", "ΔNLL ref-chat (%)" in md and "Δtop-1 ref-chat" in md
              and md.count("|---|") >= 1 and "nan" not in md)
        hdr = [l for l in md.splitlines() if l.startswith("| Language")][0]
        row = [l for l in md.splitlines() if l.startswith("| German")][0]
        check("tables: header and rows have the same number of cells", hdr.count("|") == row.count("|"))
        out = Path(t) / "rep"
        r = subprocess.run([sys.executable, str(HERE / "analyze.py"), "--results", str(root), "--ref", "gemma4-bf16",
                            "--variants", "gemma4-redhat-nvfp4,gemma4-nvidia-nvfp4", "--out", str(out)],
                           capture_output=True, text=True)
        sj = json.loads((out / "summary.json").read_text())["summary"]["gemma4-redhat-nvfp4"] if r.returncode == 0 else {}
        check("summary.json: ref-chat summary keys and sources", sj.get("ref_chat_source") == "score_refchat.parquet"
              and np.isfinite(sj.get("dnll_rel_refchat_nonen_mean", np.nan)), (r.stderr[-300:], list(sj)[-6:]))
        P = analyze.pooled(root, "gemma4", data)
        rc_ = P["ref_chat"]
        check("pooled: ref_chat section with BF16 rule passed and per-checkpoint ΔNLL",
              rc_["bf16"]["gemma4-bf16"]["rule_ok"] and "gemma4-redhat-nvfp4" in rc_["variants"]
              and rc_["variants"]["gemma4-unsloth-udq4km"]["ref"] == "gemma4-gguf-bf16" and rc_["decision"]["format"] == "reply_empty")
        md = analyze.render_pooled(P)
        check("pooled render: both reference sections, decision line", "## Reference text in the chat template" in md
              and "## Reference text, BOS-corrected" in md and "format `reply_empty`" in md and "rejected on all documents: reply" in md)
        # the real situation: BF16 <bos> documents at ~10.4 nats/token, flat -> BOS columns not measurable
        for v in ("gemma4-bf16", "gemma4-gguf-bf16"):
            f = pd.read_parquet(root / v / "score_refbos.parquet")
            f["logprobs"] = [[-10.4] * len(x) for x in f.logprobs]
            write_score(root / v, f.to_dict("records"), "score_refbos.parquet")
        per, meta = analyze.analyze(root, "gemma4-bf16", "gemma4-redhat-nvfp4")
        check("gate: BOS documents failing the rule are not reported (reason recorded); ref-chat still is",
              meta["ref_text_source"] is None and "validity rule" in meta["ref_text_reason"]
              and "dnll_rel" not in per["en"] and "dnll_rel_refchat" in per["en"], meta["ref_text_reason"])
        P = analyze.pooled(root, "gemma4", data)
        check("gate: pooled BOS section lists the checkpoints as not measurable",
              not P["ref_text"]["variants"] and "gemma4-redhat-nvfp4" in P["ref_text"]["not_measurable"]
              and not P["ref_text"]["bf16"]["gemma4-bf16"]["rule_ok"])
        check("gate: pooled render says FAILED / not measurable", "FAILED" in analyze.render_pooled(P))
        # BF16 chat-wrapped scores failing the rule -> ref-chat not measurable either
        f = pd.read_parquet(root / "gemma4-bf16" / "score_refchat.parquet")
        f["logprobs"] = [[-9.0] * len(x) for x in f.logprobs]
        write_score(root / "gemma4-bf16", f.to_dict("records"), "score_refchat.parquet")
        _, meta = analyze.analyze(root, "gemma4-bf16", "gemma4-redhat-nvfp4")
        check("gate: ref-chat not reported when its BF16 file fails the rule", meta["ref_chat_source"] is None
              and "fail the validity rule" in meta["ref_chat_reason"], meta["ref_chat_reason"])


# --------------------------------------------------------------------------------- chain (bash) with stubbed engines
FAKE_ENGINE = r'''
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["QB_CODE"])
import refchat as RC
prog, argv = Path(sys.argv[1]).name, sys.argv[2:]
def arg(k, d=None):
    return argv[argv.index(k) + 1] if k in argv else d
crash = set(os.environ.get("FAKE_CRASH", "").split(","))
for line in os.environ.get("FAKE_LOGLINES", "").split("||"):
    if line: print(line, flush=True)
if prog == "diag_gemma_ref.py":
    ok = set(os.environ.get("FAKE_DIAG_PASS", "").split())
    Path(arg("--out")).write_text(json.dumps({"formats": {f: {"rule_ok": f in ok} for f in RC.DIAG_FORMATS},
                                              "passing": [f for f in RC.ORDER if f in ok]}))
    print("[diag] done", flush=True)
    sys.exit(134 if "diag" in crash else 0)
name, out, work = arg("--name"), Path(arg("--out")), Path(arg("--work"))
out.mkdir(parents=True, exist_ok=True)
bad = set(os.environ.get("FAKE_BAD", "").split())
for s in arg("--stages").split(","):
    if (out / f"{s}.parquet").exists():
        continue
    if s == "score_refchat":
        fmt = json.loads((work / "ref_chat.json").read_text())["format"]
        prof = (10.4, 10.4, 10.4, 10.4) if fmt in bad else (3.6, 2.6, 2.0, 1.7)
        shift = 0.0 if name.endswith("-bf16") else 0.05
        rows = [{"id": r["id"], "lang": r["lang"], "set": "ref", "n_tok": len(r["ids"]) - r["start"], "chars": 0,
                 "logprobs": [-(prof[RC.bucket_of(p)] + shift) for p in range(len(r["ids"]) - r["start"])],
                 "top1": [True] * (len(r["ids"]) - r["start"])} for r in map(json.loads, open(work / "ref_chat.jsonl"))]
    else:
        rows = [{"id": "en-p0#s0", "lang": "en", "set": "own", "n_tok": 2, "chars": 0, "logprobs": [-1.0, -1.0],
                 "top1": [True, True]}]
    pd.DataFrame(rows).to_parquet(out / f"{s}.parquet")
    if prog == "qb_vllm.py" and name not in set(os.environ.get("FAKE_NOMARK", "").split(",")):
        print(f"[qb] {name} {s} done in 0.1 s", flush=True)
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write(f"{prog} {name} {arg('--stages')}\n")
if prog == "qb_gguf.py":
    print(f"[gguf] {name} done {{}}", flush=True)
sys.exit(134 if name in crash else 0)
'''

PY_STUB = r'''#!/bin/bash
REAL="__REAL__"
case "$1" in
  qb_vllm.py|qb_gguf.py|diag_gemma_ref.py) exec "$REAL" "$FAKE_ENGINE" "$@" ;;
  -c) if [[ "$2" == *"import vllm"* ]]; then echo "vllm 0.34.0 (stub)"; exit 0; fi
      if [[ "$2" == *snapshot_download* ]]; then echo "/nonexistent/snapshot"; exit 0; fi ;;
  -) script=$(cat)
     if [[ "$script" == *snapshot_download* || "$script" == *scan_cache_dir* ]]; then echo "[stub-hf] ${2:-}" >> "$FAKE_CALLS"; exit 0; fi
     exec "$REAL" - "${@:2}" <<< "$script" ;;
esac
exec "$REAL" "$@"
'''


def chain_sandbox(t: Path, tok):
    """A run-directory-like tree: code copied, stub python/nvidia-smi/sudo/timeout/sleep, 60 Gemma documents."""
    qb, stub = t / "qb", t / "stub"
    qb.mkdir(); stub.mkdir()
    for f in HERE.glob("*.py"):
        (qb / f.name).write_text(f.read_text())
    (qb / "run_followup.sh").write_text((HERE / "run_followup.sh").read_text())
    mini_work(tok, qb / "work" / "gemma4", qb / "data")
    (qb / "work" / "gemma4" / "chat.jsonl").write_text("{}\n")
    (qb / "data" / "chat_prompts.jsonl").write_text("{}\n")
    for b in ("qwen38", "gemma4"):
        write_score(qb / "results" / f"{b}-bf16", [{"id": "en-p0#s0", "lang": "en", "set": "own", "n_tok": 2, "chars": 0,
                                                     "logprobs": [-1.0, -1.0], "top1": [True, True]}])
    (stub / "python").write_text(PY_STUB.replace("__REAL__", sys.executable))
    (stub / "fake_engine.py").write_text(FAKE_ENGINE)
    for n, body in (("nvidia-smi", "echo 'RTX PRO 6000 (stub), 97887 MiB, 12.0, 580'"), ("sudo", "exit 0"),
                    ("sleep", "exit 0"), ("timeout", 'shift; exec "$@"')):
        (stub / n).write_text(f"#!/bin/bash\n{body}\n")
    for f in stub.iterdir():
        f.chmod(0o755)
    venv = t / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text(f'export PATH="{stub}:$PATH"\n')
    return qb, stub


def run_chain(t, qb, stub, stages, **env):
    e = {**os.environ, "VENV": str(t / "venv"), "ROOT": str(t), "QB": str(qb), "R": str(qb / "results"), "STAGES": stages,
         "MAINLOG": str(t / "main.log"), "QB_CODE": str(qb), "FAKE_ENGINE": str(stub / "fake_engine.py"),
         "FAKE_CALLS": str(t / "calls.txt"), "HF_HUB_OFFLINE": "1", **env}
    r = subprocess.run(["bash", str(qb / "run_followup.sh")], cwd=str(qb), env=e, capture_output=True, text=True,
                       timeout=600)
    return r.stdout + r.stderr


def test_chain_refchat():
    g, _, why = gemma_qwen_tokenizers()
    if g is None or not (HERE / "data" / "ref_text.jsonl").exists():
        skip("chain refchat", why or "data/ref_text.jsonl absent")
        return
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        qb, stub = chain_sandbox(t, g)
        R = qb / "results"
        log = run_chain(t, qb, stub, "refchat", FAKE_DIAG_PASS="reply reply_empty quoted", FAKE_BAD="reply",
                        FAKE_CRASH="gemma4-bf16,gemma4-redhat-fp8")
        calls = (t / "calls.txt").read_text().splitlines()
        dec = json.loads((R / "refchat_decision.json").read_text()) if (R / "refchat_decision.json").exists() else {}
        check("chain: reply passes the diagnostic but fails on all documents -> REFCHAT_REJECTED, file renamed",
              "REFCHAT_REJECTED reply" in log and (R / "gemma4-bf16" / "score_refchat.reply.rejected.parquet").exists(),
              log[-1500:])
        check("chain: fallback reply_empty confirmed and recorded", dec.get("verdict") == "confirmed"
              and dec.get("format") == "reply_empty" and dec.get("rejected_on_full_set") == ["reply"]
              and dec["bf16_full_set"]["rule_ok"], dec.get("format"))
        names = [v for v in "gemma4-bf16 gemma4-nvidia-nvfp4 gemma4-cyankiwi-awq gemma4-redhat-nvfp4 gemma4-redhat-fp8 "
                 "gemma4-gguf-bf16 gemma4-unsloth-udq4km gemma4-unsloth-udq4kxl".split()]
        check("chain: all 8 Gemma runs scored on the wrapped documents", all((R / v / "score_refchat.parquet").exists()
                                                                            for v in names))
        check("chain: rc 134 after the done marker = TEARDOWN_CRASH, not SOFT_FAIL",
              "TEARDOWN_CRASH gemma4-bf16 rc=134" in log and "TEARDOWN_CRASH gemma4-redhat-fp8 rc=134" in log
              and "SOFT_FAIL" not in log and "ALL_DONE failed=[]" in log, [l for l in log.splitlines() if "SOFT" in l][:3])
        check("chain: no Qwen units by default (REFCHAT_QWEN=0)", not any("qwen38" in c for c in calls if ".py" in c))
        check("chain: the BF16 GGUF engine control is checked against the rule",
              "CHECK_OK" in log and "gguf-bf16/score_refchat.parquet" in log)
        check("chain: run-1 and follow-up 1 files untouched (only score_refchat* written)",
              sorted(p.name for p in (R / "gemma4-bf16").iterdir() if p.suffix == ".parquet")
              == ["score.parquet", "score_refchat.parquet", "score_refchat.reply.rejected.parquet"])
        n_calls = len([c for c in calls if ".py" in c])
        log2 = run_chain(t, qb, stub, "refchat")
        calls2 = (t / "calls.txt").read_text().splitlines()
        check("chain: relaunch resumes: every unit skipped, no engine started, same decision",
              len([c for c in calls2 if ".py" in c]) == n_calls and log2.count("[skip]") == 8
              and json.loads((R / "refchat_decision.json").read_text())["format"] == "reply_empty", log2[-600:])
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        qb, stub = chain_sandbox(t, g)
        log = run_chain(t, qb, stub, "refchat", FAKE_DIAG_PASS="", FAKE_CRASH="diag")
        dec = json.loads((qb / "results" / "refchat_decision.json").read_text())
        check("chain: no format passes the diagnostic -> REFCHAT_NOT_MEASURABLE, no unit run",
              "REFCHAT_NOT_MEASURABLE" in log and dec["verdict"] == "not_measurable"
              and not any(".py" in c for c in (t / "calls.txt").read_text().splitlines()), log[-800:])
        check("chain: diag rc 134 with its JSON written = TEARDOWN_CRASH", "TEARDOWN_CRASH diag rc=134" in log)
        log = run_chain(t, qb, stub, "refchat")
        check("chain: relaunch after not-measurable skips the stage", "says not measurable" in log)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        qb, stub = chain_sandbox(t, g)
        log = run_chain(t, qb, stub, "refchat", FAKE_DIAG_PASS="reply", FAKE_BAD="reply")
        dec = json.loads((qb / "results" / "refchat_decision.json").read_text())
        check("chain: the only passing format fails on all documents -> not measurable",
              dec["verdict"] == "not_measurable" and dec["rejected_on_full_set"] == ["reply"]
              and not (qb / "results" / "gemma4-nvidia-nvfp4" / "score_refchat.parquet").exists())


def test_chain_unit_teardown():
    """unit() from run_followup.sh with a stub engine: rc 134 after the done marker -> TEARDOWN_CRASH and the
    configuration check still runs; rc 134 without the marker -> SOFT_FAIL; check failure -> invalidated."""
    src = (HERE / "run_followup.sh").read_text()
    funcs = src[src.index("vinfo(){"):src.index("# per base: SFX_")]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        qb, stub = t / "qb", t / "stub"
        qb.mkdir(); stub.mkdir()
        for f in HERE.glob("*.py"):
            (qb / f.name).write_text(f.read_text())
        (stub / "python").write_text(PY_STUB.replace("__REAL__", sys.executable))
        (stub / "fake_engine.py").write_text(FAKE_ENGINE)
        (stub / "timeout").write_text('#!/bin/bash\nshift; exec "$@"\n')
        (stub / "sleep").write_text("#!/bin/bash\nexit 0\n")
        for f in stub.iterdir():
            f.chmod(0o755)
        (t / "funcs.sh").write_text(funcs)
        marlin = ("Weight-only FP4 compression will be used leveraging the Marlin kernel.||"
                  "INFO Using MARLIN NvFp4 MoE backend.")
        cases = (("crash after marker, check ok", "gemma4-redhat-nvfp4@w4a16", dict(FAKE_CRASH="gemma4-redhat-nvfp4@w4a16",
                  FAKE_LOGLINES=marlin), 0, ["TEARDOWN_CRASH gemma4-redhat-nvfp4@w4a16 rc=134", "CHECK_OK"]),
                 ("crash after marker, check fails", "gemma4-redhat-nvfp4@w4a16", dict(FAKE_CRASH="gemma4-redhat-nvfp4@w4a16",
                  FAKE_LOGLINES="INFO Using FLASHINFER_CUTLASS NvFp4 MoE backend"), 1, ["TEARDOWN_CRASH", "CHECK_FAIL",
                                                                                         "SOFT_FAIL"]),
                 ("crash without marker", "gemma4-redhat-nvfp4@w4a16", dict(FAKE_CRASH="gemma4-redhat-nvfp4@w4a16",
                  FAKE_NOMARK="gemma4-redhat-nvfp4@w4a16", FAKE_LOGLINES=marlin), 1, ["SOFT_FAIL gemma4-redhat-nvfp4@w4a16 rc=134"]),
                 ("clean exit", "gemma4-redhat-nvfp4@w4a16", dict(FAKE_LOGLINES=marlin), 0, ["CHECK_OK"]))
        for label, v, env, want_rc, want in cases:
            R = t / f"res_{label.replace(' ', '_').replace(',', '')}"
            script = (f'source "{t}/funcs.sh"; R="{R}"; L="{t}/logs"; W="{t}/work"; DQ="{t}/dq"; VTIMEOUT=60; FAILED=""\n'
                      f'stamp(){{ echo "=== $*"; }}; soft(){{ echo "SOFT_FAIL $*"; FAILED="$FAILED $1"; }}\n'
                      f'mkdir -p "$L" "$W/gemma4"; cd "{qb}"; unit {v} score own w4a16 ""; echo "UNIT_RC=$?"\n')
            e = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "QB_CODE": str(qb),
                 "FAKE_ENGINE": str(stub / "fake_engine.py"), "FAKE_CALLS": str(t / "calls.txt"), **env}
            r = subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True, timeout=120)
            out = r.stdout + r.stderr
            got_rc = int(out.split("UNIT_RC=")[-1].split()[0]) if "UNIT_RC=" in out else -1
            inv = (R / v / "INVALID.txt").exists()
            check(f"unit teardown: {label} -> rc {want_rc}{', invalidated' if 'fails' in label else ''}",
                  got_rc == want_rc and all(w in out for w in want) and inv == ("fails" in label)
                  and (("TEARDOWN_CRASH" in out) == ("marker," in label)), out[-500:])


# ------------------------------------------------------------------------------------------------ 3. integration
def test_integration():
    R = Path(os.environ.get("QB_RESULTS", HERE / "results_raw"))
    if not (R / "gemma4-bf16" / "score.parquet").exists():
        skip("integration", f"{R} not present (set QB_RESULTS to run-1 results)")
        return
    import checks
    checks.load_seq(R)
    with tempfile.TemporaryDirectory() as t:
        groups = {"gemma4": ("gemma4-bf16", "gemma4-nvidia-nvfp4,gemma4-cyankiwi-awq,gemma4-redhat-nvfp4,"
                                            "gemma4-redhat-fp8,gemma4-gguf-bf16"),
                  "qwen38_gguf": ("qwen38-gguf-bf16", "qwen38-unsloth-udq4km,qwen38-unsloth-udq4kxl")}
        for rep, (ref, vs) in groups.items():
            subprocess.run([sys.executable, str(HERE / "analyze.py"), "--results", str(R), "--ref", ref, "--variants",
                            vs, "--out", f"{t}/{rep}", "--legacy-ci"], check=True, capture_output=True)
            same = json.loads((Path(t) / rep / "summary.json").read_text()) == checks.legacy_summary(rep)
            check(f"integration: --legacy-ci report_{rep} equals checks.legacy_summary", same)
    worst, n = 0.0, 0
    for base in ("qwen38", "gemma4"):
        P = analyze.pooled(R, base, HERE / "data")
        for v, r in P["variants"].items():
            if r["reference_row"] or f"B.kl_en_x1000.{v}" not in checks.EXPECT:   # follow-up variants: checks_followup
                continue
            for k, x in ((f"B.kl_en_x1000.{v}", 1000 * r["kl_en"]), (f"B.geo_gap.{v}", r["geo_gap"][0]),
                         (f"B.geo_gap_lo.{v}", r["geo_gap"][1]), (f"B.geo_gap_hi.{v}", r["geo_gap"][2]),
                         (f"B.core_median_gap_no_translation.{v}", r["core_median_gap_no_translation"]),
                         (f"E.instruct_is_over_core.{v}", r["tail"]["is_over_core"])):
                e, tol = checks.EXPECT[k]
                worst, n = max(worst, abs(x - e) / tol), n + 1
        for c in P["contrasts"]:
            tag = {("qwen38-radixark-nvfp4", "qwen38-nvidia-nvfp4"): "qwen_radixark_vs_nvidia",
                   ("qwen38-fp8", "qwen38-nvidia-nvfp4"): "qwen_fp8_vs_nvidia",
                   ("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4"): "gemma_redhat_vs_nvidia",
                   ("gemma4-unsloth-udq4km", "gemma4-nvidia-nvfp4"): "gemma_udq4km_vs_nvidia"}.get((c["a"], c["b"]))
            if tag:
                for i, suf in enumerate(("", "_lo", "_hi")):
                    e, tol = checks.EXPECT[f"C.{tag}.did{suf}"]
                    worst, n = max(worst, abs(c["did"][i] - e) / tol), n + 1
    check("integration: --pooled reproduces checks.py (both bases: points and CIs, same seed)", worst <= 1.0 and n > 0,
          f"max |diff|/tol = {worst:.3f} over {n} values")


def test_item_export():
    """The Hub item files carry correctness and answer agreement only: no predicted answer, no key."""
    import tables
    with tempfile.TemporaryDirectory() as td:
        res = Path(td)
        gold = [0, 1, 2, 3]
        answers = {"m-bf16": [0, 1, 2, 0], "m-q": [0, 2, 2, 1]}
        for v, preds in answers.items():
            (res / v).mkdir()
            pd.DataFrame({"id": [f"en-belebele-{i}" for i in range(4)], "lang": "en", "bench": "belebele",
                          "item": [str(i) for i in range(4)], "answer": gold, "pred": preds,
                          "correct": [p == g for p, g in zip(preds, gold)]}).to_parquet(res / v / "mc.parquet")
        d = tables.item_rows(res, {"m-q": "m-bf16"}, "mc.parquet", ["id", "lang", "bench", "item"])
        check("items: no answer-valued column", not {"pred", "answer", "gold"} & set(d.columns), str(list(d.columns)))
        q = d[d.variant == "m-q"].set_index("item")
        check("items: same_answer_as_reference", list(q.same_answer_as_reference) == [True, False, True, False])
        check("items: BF16 root has no reference", d[d.variant == "m-bf16"].same_answer_as_reference.isna().all()
              and d[d.variant == "m-bf16"].reference.isna().all())
        check("items: flip share as analyze (50%)", 100 * (1 - q.same_answer_as_reference.astype(bool).mean()) == 50.0)


def main():
    for f in (test_run1_analysis, test_bos, test_clustered_bootstrap, test_pooled, test_variants, test_lid_and_finish,
              test_fidelity_v2, test_chain_helpers, test_qb_helpers, test_dequant, test_dequant_real_names,
              test_refchat_rule, test_refchat_formats, test_refchat_prepare_and_checks, test_diag_records,
              test_analyze_refchat, test_chain_unit_teardown, test_chain_refchat, test_item_export, test_integration):
        print(f"--- {f.__name__}")
        f()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}"
          + (f" ({len(SKIPS)} skipped: {', '.join(SKIPS)})" if SKIPS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
