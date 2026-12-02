"""Run one checkpoint through the ML-QuantBench stages with vLLM (offline LLM API), from pre-tokenized inputs.

  python qb_vllm.py --model nvidia/Qwen3.8-27B-NVFP4 --revision REV --name qwen38-nvidia-nvfp4 \
      --work work/qwen38 --out results/qwen38-nvidia-nvfp4 --stages score,mc,mgsm,fidelity
  python qb_vllm.py --model Qwen/Qwen3.8-27B --name qwen38-bf16 --work work/qwen38 --out results/qwen38-bf16 \
      --stages sample,score,mc,mgsm,fidelity          # the BF16 reference also samples the KL texts

Stages (each writes one file into --out; a stage whose file exists is skipped, so reruns resume):
  sample    BF16 only. 2 responses per chat prompt, pure ancestral sampling (T=1, top_p=1, top_k=off), 384 tokens,
            fixed seeds -> work/samples.jsonl. Scoring these under each checkpoint estimates KL(BF16 || quant) per
            token as mean(logp_bf16 - logp_quant) over response tokens (Monte-Carlo, unbiased for x ~ BF16).
  score     teacher-forced log-prob of every token of (a) the WMT24++ reference documents and (b) the BF16 samples
            (response tokens only), plus whether that token is this checkpoint's top-1 -> score.parquet
  mc        first-answer-token log-probs of A/B/C/D (top-20 logprobs, greedy, 1 token) -> mc.parquet
  mgsm      greedy step-by-step answer, 768 tokens -> mgsm.parquet (parsed number, correct)
  fidelity  greedy reply to every chat prompt, 256 tokens -> fidelity.parquet (text; language ID runs in analyze.py)
  score_refbos  follow-up: teacher-forced scoring of work/ref_bos.jsonl only (the reference documents
            re-tokenized with the corrected BOS prefix, prepare.py --only ref) -> score_refbos.parquet; the first
            run's score.parquet is left untouched. analyze.py takes ref-text metrics from it when both sides have it.
  score_refchat  follow-up 2: work/ref_chat.jsonl (run-1 document ids inside the model's chat template, refchat.py;
            each row carries its own "start" = first document token) -> score_refchat.parquet
--sets restricts the score stage to "own" (BF16 samples) or "ref" (reference documents); default both.

Thinking is off everywhere (chat templates applied in prepare.py with enable_thinking=False).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_parquet(rows, path):
    import pandas as pd
    tmp = path.with_suffix(".tmp.parquet")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def make_llm(a):
    from vllm import LLM
    kw = dict(model=a.model, revision=a.revision, tokenizer=a.tokenizer or a.model,
              tokenizer_revision=a.tokenizer_revision if a.tokenizer else a.revision, trust_remote_code=False,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, max_num_seqs=a.max_num_seqs,
              max_num_batched_tokens=a.max_batched_tokens, seed=0, max_logprobs=20,
              # text only (Qwen3.8 and Gemma 4 are multimodal); prefix caching off: on hybrid Gated-DeltaNet models
              # (Qwen3.8) it switches the recurrent-state cache mode, and inputs share few prefixes anyway
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}, enable_prefix_caching=False)
    if a.quantization:
        kw["quantization"] = a.quantization
    if a.kv_cache_dtype:
        kw["kv_cache_dtype"] = a.kv_cache_dtype
    if a.extra:
        kw.update(json.loads(a.extra))
    return LLM(**kw)


def tp(ids):
    from vllm.inputs import TokensPrompt
    return TokensPrompt(prompt_token_ids=ids)


def run_sample(llm, a):
    from vllm import SamplingParams
    chat = load(a.work / "chat.jsonl")
    reqs, meta = [], []
    for r in chat:
        for k in range(a.n_samples):
            seed = int(hashlib.sha1(f"{r['id']}:{k}".encode()).hexdigest()[:8], 16) % (2**31)
            reqs.append(tp(r["ids"]))
            meta.append((r, k, SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, max_tokens=384,
                                              seed=seed, logprobs=0)))
    outs = llm.generate(reqs, [m[2] for m in meta], use_tqdm=True)
    with open(a.work / "samples.tmp", "w") as f:
        for (r, k, _), o in zip(meta, outs):
            c = o.outputs[0]
            f.write(json.dumps({"id": f"{r['id']}#s{k}", "lang": r["lang"], "kind": r["kind"], "prompt_len": len(r["ids"]),
                                "ids": r["ids"] + list(c.token_ids), "finish": c.finish_reason}) + "\n")
    os.replace(a.work / "samples.tmp", a.work / "samples.jsonl")


def score_seqs(work, sets=("ref", "own"), ref_file="ref.jsonl"):
    """Sequences of the score stage. Reference documents start scoring at position 1: with a BOS prefix (Gemma) that
    is the first text token, without one (Qwen) the first text token has no context and is skipped, as in run 1."""
    seqs = []
    if "ref" in sets:
        seqs += [dict(r, set="ref", start=r.get("start", 1)) for r in load(work / ref_file)]
    samples = work / "samples.jsonl"
    if "own" in sets:
        if not samples.exists():
            raise SystemExit(f"{samples} missing: the own-sample KL needs the BF16 samples")
        seqs += [dict(r, set="own", start=r["prompt_len"]) for r in load(samples)]
    return [s for s in seqs if len(s["ids"]) - s["start"] > 0]


def run_score(llm, a, out, seqs=None):
    from vllm import SamplingParams
    if seqs is None:
        seqs = score_seqs(a.work, a.sets)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1, detokenize=False)
    outs = llm.generate([tp(s["ids"][: a.max_model_len - 1]) for s in seqs], sp, use_tqdm=True)
    rows = []
    for s, o in zip(seqs, outs):
        ids = s["ids"][: a.max_model_len - 1]
        pl = o.prompt_logprobs
        lps, top1 = [], []
        for t in range(max(s["start"], 1), len(ids)):
            d = pl[t] or {}
            tok = ids[t]
            lp = d[tok].logprob if tok in d else float("nan")
            lps.append(lp)
            top1.append(bool(tok in d and d[tok].rank == 1))
        rows.append({"id": s["id"], "lang": s["lang"], "set": s["set"], "n_tok": len(lps), "chars": s.get("chars", 0),
                     "logprobs": lps, "top1": top1})
    write_parquet(rows, out)


# reference-text stages of the follow-ups: stage -> document file in --work (scored as set "ref" only)
REF_STAGES = {"score_refbos": "ref_bos.jsonl", "score_refchat": "ref_chat.jsonl"}


def run_score_ref(llm, a, out, stage):
    run_score(llm, a, out, seqs=score_seqs(a.work, ("ref",), REF_STAGES[stage]))


def run_mc(llm, a, out):
    from vllm import SamplingParams
    items = load(a.work / "mc.jsonl")
    letters = json.loads((a.work / "letters.json").read_text())
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, detokenize=False)
    outs = llm.generate([tp(r["ids"]) for r in items], sp, use_tqdm=True)
    rows = []
    for r, o in zip(items, outs):
        d = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        lp = []
        for L in "ABCD":
            vals = [d[i].logprob for i in letters[L] if i in d]
            lp.append(max(vals) if vals else -math.inf)
        top = o.outputs[0].token_ids[0] if o.outputs[0].token_ids else -1
        fmt = any(top in letters[L] for L in "ABCD")
        pred = max(range(4), key=lambda i: lp[i]) if any(math.isfinite(x) for x in lp) else -1
        rows.append({"id": r["id"], "lang": r["lang"], "bench": r["bench"], "item": r["item"], "answer": r["answer"],
                     "pred": pred, "correct": pred == r["answer"], "format_ok": fmt, "lp": lp})
    write_parquet(rows, out)


NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_answer(text):
    t = text.replace("٫", ".").replace("٬", ",")
    m = re.findall(r"Answer\s*[:：]\s*\**\s*(-?[\d,]+(?:\.\d+)?)", t, flags=re.I)
    cand = m[-1] if m else (NUM.findall(t)[-1] if NUM.findall(t) else None)
    if cand is None:
        return None
    try:
        return float(cand.replace(",", ""))
    except ValueError:
        return None


def run_mgsm(llm, a, out):
    from vllm import SamplingParams
    items = load(a.work / "mgsm.jsonl")
    sp = SamplingParams(max_tokens=768, temperature=0.0)
    outs = llm.generate([tp(r["ids"]) for r in items], sp, use_tqdm=True)
    rows = []
    for r, o in zip(items, outs):
        text = o.outputs[0].text
        p = parse_answer(text)
        rows.append({"id": r["id"], "lang": r["lang"], "item": r["item"], "gold": r["answer_number"], "pred": p,
                     "correct": p is not None and abs(p - r["answer_number"]) < 1e-6, "text": text,
                     "finish": o.outputs[0].finish_reason})
    write_parquet(rows, out)


def run_fidelity(llm, a, out):
    from vllm import SamplingParams
    chat = load(a.work / "chat.jsonl")
    sp = SamplingParams(max_tokens=256, temperature=0.0)
    outs = llm.generate([tp(r["ids"]) for r in chat], sp, use_tqdm=True)
    rows = [{"id": r["id"], "lang": r["lang"], "kind": r["kind"], "text": o.outputs[0].text,
             "n_tok": len(o.outputs[0].token_ids)} for r, o in zip(chat, outs)]
    write_parquet(rows, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tokenizer", default=None, help="tokenizer repo (default: --model)")
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", default="score,mc,mgsm,fidelity")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--kv-cache-dtype", default=None)
    ap.add_argument("--extra", default=None, help="JSON dict of extra vllm.LLM kwargs")
    ap.add_argument("--sets", default="ref,own", help="score stage: which sequence sets to score")
    ap.add_argument("--n-samples", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-batched-tokens", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    a = ap.parse_args()
    a.sets = tuple(x for x in a.sets.split(",") if x)
    assert set(a.sets) <= {"ref", "own"} and a.sets, a.sets
    a.out.mkdir(parents=True, exist_ok=True)
    stages = a.stages.split(",")
    todo = [s for s in stages if not (a.out / f"{s}.parquet").exists() and not (s == "sample" and (a.work / "samples.jsonl").exists())]
    if not todo:
        print("[qb] nothing to do"); return
    t0 = time.time()
    llm = make_llm(a)
    load_s = time.time() - t0
    timing = {"load_s": round(load_s, 1)}
    for s in todo:
        t = time.time()
        if s == "sample":
            run_sample(llm, a)
        elif s in REF_STAGES:
            run_score_ref(llm, a, a.out / f"{s}.parquet", s)
        else:
            {"score": run_score, "mc": run_mc, "mgsm": run_mgsm, "fidelity": run_fidelity}[s](llm, a, a.out / f"{s}.parquet")
        timing[s] = round(time.time() - t, 1)
        print(f"[qb] {a.name} {s} done in {timing[s]} s", flush=True)
    import vllm
    import torch
    meta = {"name": a.name, "model": a.model, "revision": a.revision, "quantization": a.quantization,
            "runtime": f"vllm {vllm.__version__}", "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "timing": timing, "args": {k: str(v) for k, v in vars(a).items()}}
    update_meta(a.out, meta, a.work, own_scored="score" in todo and "own" in a.sets)


def update_meta(out, meta, work, own_scored):
    """Merge into meta.json, keeping earlier runs: timings are merged, each invocation is appended to 'runs', and
    own_samples_sha1 (which BF16 sample set the own-sample scores belong to; analyze.py pairs variants by it) is set
    only by the invocation that actually scored the samples."""
    old = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    runs = old.pop("runs", []) + [{k: meta[k] for k in ("timing", "args") if k in meta}]
    timing = {**old.get("timing", {}), **meta.get("timing", {})}
    old.update(meta)
    old.update({"timing": timing, "runs": runs})
    if own_scored:
        old["own_samples_sha1"] = hashlib.sha1((work / "samples.jsonl").read_bytes()).hexdigest()
    (out / "meta.json").write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
