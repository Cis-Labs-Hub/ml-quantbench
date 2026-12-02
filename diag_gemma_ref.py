"""Why does Gemma 4 26B-A4B-it BF16 score human reference text at 10.4 nats/token after <bos>? (follow-up 2)

Scores 2 documents per language (60, run-1 token ids) under every format of refchat.DIAG_FORMATS with vLLM
(enforce_eager: no compile, the engine is up in about the time it takes to read the weights), top-20 prompt
log-probs at every document position, and reports per format:
  NLL (pooled, by document position bucket 0-4 / 4-16 / 16-64 / 64+, per language), top-1 share,
  control-token mass: probability on the tokenizer's special tokens (<|turn>, <turn|>, <eos>, <|channel>, ...) within
    the returned top-20 (a lower bound on the true mass), share of positions whose argmax is a control token, and
    the NLL renormalised over ordinary tokens, -log p(x) + log(1 - control mass) (an upper bound on it),
  top-20 coverage (probability inside the top 20) and the top-5 predictions next to the true token at a few positions
    of three documents (en, ru, th),
then applies the pre-registered rule (refchat.RULE) to the formats of refchat.ORDER and records the first that passes.
run_followup.sh (stage refchat) reads `formats[f].rule_ok` from the JSON; the final decision is re-checked on all
1,800 documents of the BF16 refchat unit.

  python diag_gemma_ref.py --model google/gemma-4-26B-A4B-it --revision REV --tokenizer google/gemma-4-26B-A4B-it \
      --tokenizer-revision REV --work work/gemma4 --data data --out results/diag_gemma_ref.json
  python diag_gemma_ref.py ... --dry-run     # CPU: build and check the sequences, no model
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refchat as RC  # noqa: E402

SHOW_LANGS = ("en", "ru", "th")
SHOW_POS = (0, 1, 2, 5, 20, 100)


def pick_docs(ref_rows, per_lang):
    seen, out = {}, []
    for r in ref_rows:
        k = seen.get(r["lang"], 0)
        if k < per_lang:
            out.append(r)
            seen[r["lang"]] = k + 1
    return out


def special_ids(tok):
    s = set(int(i) for i in (getattr(tok, "all_special_ids", None) or []))
    s |= {int(i) for i, t in (getattr(tok, "added_tokens_decoder", None) or {}).items() if getattr(t, "special", False)}
    return s


def build(tok, docs, formats):
    """{fmt: [seq dict]}; every seq's ids[doc_offset:] is the run-1 document (asserted)."""
    seqs, prefixes = {}, {}
    for f in formats:
        try:
            pre, text, ds = RC.prefix(tok, f)
        except ValueError as e:
            print(f"[diag] format {f} skipped: {e}", flush=True)
            continue
        prefixes[f] = {"ids": pre, "text": text}
        seqs[f] = []
        for r in docs:
            w = RC.wrap(pre, r["ids"], ds)
            assert w["ids"][w["doc_offset"]:] == r["ids"], (f, r["id"])
            seqs[f].append({**w, "id": r["id"], "lang": r["lang"], "first_pos": w["start"] - w["doc_offset"]})
    return seqs, prefixes


def position_record(ids, start, pl, special, k=20):
    """From vLLM prompt_logprobs (list of {token_id: Logprob(logprob, rank)} or None per position) to per-position
    arrays for t >= start: true-token logprob, top-1 flag, control mass in top-k, argmax-is-control, top-k mass."""
    lp, t1, cm, ac, cov, tops = [], [], [], [], [], []
    for t in range(start, len(ids)):
        d = pl[t] or {}
        tok = ids[t]
        x = d.get(tok)
        lp.append(x.logprob if x is not None else float("nan"))
        t1.append(bool(x is not None and x.rank == 1))
        top = sorted(((v.rank, i, v.logprob) for i, v in d.items() if v.rank is not None and v.rank <= k))
        cm.append(sum(math.exp(l) for _, i, l in top if i in special))
        ac.append(bool(top and top[0][1] in special))
        cov.append(sum(math.exp(l) for _, _, l in top))
        tops.append([(i, l) for _, i, l in top[:5]])
    return {"lp": lp, "top1": t1, "ctrl_mass": cm, "argmax_ctrl": ac, "coverage": cov, "top5": tops}


def summarize(seqs, recs, tok, special):
    st = RC.position_stats((s["lang"], r["lp"], s["first_pos"], r["top1"]) for s, r in zip(seqs, recs))
    lp = np.concatenate([np.asarray(r["lp"], float) for r in recs])
    cm = np.concatenate([np.asarray(r["ctrl_mass"], float) for r in recs])
    ok = np.isfinite(lp)
    renorm = -lp[ok] + np.log(np.clip(1 - cm[ok], 1e-9, None))
    st.update({"ctrl_mass_mean": float(cm.mean()),
               "argmax_ctrl_share": float(np.concatenate([np.asarray(r["argmax_ctrl"], float) for r in recs]).mean()),
               "nll_renorm_ordinary": float(renorm.mean()),
               "top20_coverage_mean": float(np.concatenate([np.asarray(r["coverage"], float) for r in recs]).mean())})
    am = {}
    for r in recs:
        for row in r["top5"]:
            if row:
                am[row[0][0]] = am.get(row[0][0], 0) + 1
    tot = sum(am.values()) or 1
    st["most_common_argmax"] = [(tok.convert_ids_to_tokens(int(i)), round(c / tot, 3))
                                for i, c in sorted(am.items(), key=lambda x: -x[1])[:8]]
    return st


def examples(seqs, recs, tok):
    out = []
    for lang in SHOW_LANGS:
        j = next((i for i, s in enumerate(seqs) if s["lang"] == lang), None)
        if j is None:
            continue
        s, r = seqs[j], recs[j]
        rows = []
        for p in SHOW_POS:
            q = p - s["first_pos"]
            if 0 <= q < len(r["lp"]):
                true = s["ids"][s["doc_offset"] + p]
                rows.append({"pos": p, "true": tok.convert_ids_to_tokens(int(true)),
                             "p_true": math.exp(r["lp"][q]) if np.isfinite(r["lp"][q]) else None,
                             "ctrl_mass": round(r["ctrl_mass"][q], 4),
                             "top5": [(tok.convert_ids_to_tokens(int(i)), round(math.exp(l), 4)) for i, l in r["top5"][q]]})
        out.append({"id": s["id"], "lang": lang, "positions": rows})
    return out


def table(res):
    L = ["| format | NLL | top-1 | 0-4 | 4-16 | 16-64 | 64+ | late/early | ctrl mass | argmax ctrl | NLL renorm | rule |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for f, st in res.items():
        b = [x["nll"] for x in st["buckets"]]
        rule = "n/a" if st.get("rule_ok") is None else ("PASS" if st["rule_ok"] else "fail: " + "; ".join(st["fails"]))
        L.append(f"| {f} | {st['nll']:.3f} | {st['top1']:.3f} | " + " | ".join(f"{x:.2f}" for x in b)
                 + f" | {st['late_16_plus'] / st['early_4_16']:.3f} | {st['ctrl_mass_mean']:.3f} | "
                   f"{st['argmax_ctrl_share']:.3f} | {st['nll_renorm_ordinary']:.3f} | {rule} |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--work", type=Path, required=True, help="work/<base> with the run-1 ref.jsonl")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-lang", type=int, default=2)
    ap.add_argument("--formats", default=",".join(RC.DIAG_FORMATS))
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.tokenizer_revision)
    ref = RC.load(a.work / "ref.jsonl")
    texts = {r["id"]: r["text"] for r in RC.load(a.data / "ref_text.jsonl")}
    docs = pick_docs(ref, a.per_lang)
    bad = [r["id"] for r in docs if tok(texts[r["id"]], add_special_tokens=False)["input_ids"] != r["ids"]]
    if bad:
        raise SystemExit(f"tokenizer does not reproduce the run-1 ids for {bad[:3]}")
    formats = [f for f in a.formats.split(",") if f]
    seqs, prefixes = build(tok, docs, formats)
    special = special_ids(tok)
    print(f"[diag] {len(docs)} documents, formats {list(seqs)}, {len(special)} control tokens", flush=True)
    for f, p in prefixes.items():
        print(f"[diag] {f}: prefix {p['ids']} {p['text']!r}", flush=True)
    if a.dry_run:
        a.out.write_text(json.dumps({"dry_run": True, "docs": [r["id"] for r in docs], "prefixes": prefixes,
                                     "n_tokens": {f: sum(len(s["ids"]) for s in v) for f, v in seqs.items()}}, indent=1))
        print(f"[diag] dry run written {a.out}", flush=True)
        return 0
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, revision=a.revision, tokenizer=a.tokenizer, tokenizer_revision=a.tokenizer_revision,
              max_model_len=4096, gpu_memory_utilization=a.gpu_mem, max_num_seqs=64, max_num_batched_tokens=8192,
              seed=0, max_logprobs=a.topk, enforce_eager=True, enable_prefix_caching=False,
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
    t_load = time.time() - t0
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=a.topk, detokenize=False)
    flat = [(f, s) for f, v in seqs.items() for s in v]
    outs = llm.generate([TokensPrompt(prompt_token_ids=s["ids"]) for _, s in flat], sp, use_tqdm=False)
    recs = {f: [] for f in seqs}
    for (f, s), o in zip(flat, outs):
        recs[f].append(position_record(s["ids"], s["start"], o.prompt_logprobs, special, a.topk))
    res, ex = {}, {}
    for f in seqs:
        st = summarize(seqs[f], recs[f], tok, special)
        if f in RC.ORDER:
            ok, why = RC.rule(st)
            st.update({"rule_ok": ok, **why})
        else:
            st["rule_ok"] = None
        res[f] = st
        ex[f] = examples(seqs[f], recs[f], tok)
    passing = [f for f in RC.ORDER if res.get(f, {}).get("rule_ok")]
    out = {"model": a.model, "revision": a.revision, "docs": [r["id"] for r in docs], "prefixes": prefixes,
           "rule": RC.RULE, "order": list(RC.ORDER), "formats": res, "passing": passing,
           "chosen": passing[0] if passing else None, "examples": ex,
           "load_s": round(t_load, 1), "seconds": round(time.time() - t0, 1)}
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, default=float))
    tmp.replace(a.out)
    print(table(res), flush=True)
    for f in ("bos", RC.ORDER[0]):
        for e in ex.get(f, [])[:3]:
            print(f"[diag] {f} {e['id']}:", flush=True)
            for p in e["positions"]:
                pt = "nan" if p["p_true"] is None else f"{p['p_true']:.4f}"
                print(f"    pos {p['pos']:>3} true {p['true']!r} p={pt} ctrl={p['ctrl_mass']}  top5 "
                      + ", ".join(f"{t!r}:{q}" for t, q in p["top5"]), flush=True)
    for f, st in res.items():
        print(f"[diag] {f} most common argmax: {st['most_common_argmax']}", flush=True)
        print(f"[diag] {f} per language: " + " ".join(f"{l} {v:.2f}" for l, v in st["by_lang"].items()), flush=True)
    print(f"[diag] passing (pre-registered order {list(RC.ORDER)}): {passing}; chosen {out['chosen']}", flush=True)
    print(f"[diag] done in {out['seconds']} s (engine {out['load_s']} s) -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
