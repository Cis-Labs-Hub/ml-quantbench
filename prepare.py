"""Tokenize every ML-QuantBench input once per base model, so every checkpoint of that model (BF16, FP8, NVFP4, AWQ,
GGUF) is fed the identical token ids. Runs on the GPU machine (needs only the base model's tokenizer + chat template).

  python prepare.py --base Qwen/Qwen3.8-27B --revision REV --data data --out work/qwen38
writes  ref.jsonl      {id, lang, doc_id, ids}                       raw text, prefixed as ref_prefix() decides
        chat.jsonl     {id, lang, kind, ids}                         chat template, generation prompt, thinking off
        mc.jsonl       {id, lang, bench, item, answer, ids}          chat template, thinking off
        mgsm.jsonl     {id, lang, item, answer_number, ids}          chat template, thinking off
        letters.json   token ids that spell A/B/C/D as the first answer token (with and without a leading space)

  python prepare.py --base google/gemma-4-26B-A4B-it --revision REV --data data --out work/gemma4 \
      --only ref --ref-name ref_bos.jsonl     # follow-up: rewrite only the reference documents, under a new name

Reference-text prefix (README.md, Controls: V1). The first run used
`[bos] if tok.add_bos_token else []`, which gave Gemma 4 no BOS: its tokenizer_config.json declares bos_token
"<bos>" (id 2) but no add_bos_token (transformers reports False) and the tokenizer.json post-processor adds nothing,
while the model's own chat template starts every conversation with {{ bos_token }}. Gemma BF16 then scored the raw
documents at 6.91 nats/token (first token 15.90). ref_prefix() now follows the chat template: whatever special token
the template emits before the first turn, if it is the tokenizer's BOS, is what the model was trained to see at the
start of a sequence. Results per base model (verified on the pinned revisions, transformers 5.12.1):
  google/gemma-4-26B-A4B-it@4d7ae49  bos_token=<bos> (2), add_bos_token False, chat starts [2, 105, ...] -> [2]
  Qwen/Qwen3.8-27B@3756181           bos_token=None, add_bos_token False, chat starts <|im_start|>     -> []  (unchanged)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MC_TEMPLATE = ("{context}Question: {question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n\n"
               "Answer with the letter of the correct option only.")
MGSM_SUFFIX = "\n\nSolve the problem step by step. End your reply with a final line of the form 'Answer: <number>'."


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def chat_ids(tok, text, thinking=False):
    kw = {"enable_thinking": thinking}
    msgs = [{"role": "user", "content": text}]
    try:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
    except TypeError:
        out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if isinstance(out, dict) or hasattr(out, "input_ids"):
        out = out["input_ids"]
    return list(map(int, out))


def ref_prefix(tok):
    """Token ids placed before raw reference text. See the module docstring: BOS exactly when the model's chat template
    starts sequences with the tokenizer's BOS token (Gemma 4), or when the tokenizer itself adds one
    (add_bos_token=True, e.g. Llama); nothing for tokenizers without a BOS (Qwen3.8, whose chat template starts with
    <|im_start|> and whose pretraining documents carry no prefix token)."""
    bos = tok.bos_token_id
    if bos is None:
        return []
    if getattr(tok, "add_bos_token", False):
        return [int(bos)]
    first = chat_ids(tok, "x")[:1] if getattr(tok, "chat_template", None) else []
    return [int(bos)] if first == [bos] else []


def mc_text(r):
    ctx = f"{r['context']}\n\n" if r.get("context") else ""
    a, b, c, d = r["options"]
    return MC_TEMPLATE.format(context=ctx, question=r["question"], a=a, b=b, c=c, d=d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="rows per language and file (smoke tests)")
    ap.add_argument("--only", default="", choices=["", "ref"], help="'ref': write only the reference documents")
    ap.add_argument("--ref-name", default="ref.jsonl", help="file name for the reference documents")
    a = ap.parse_args()
    only = {a.only} if a.only else set()
    want = lambda k: not only or k in only
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base, revision=a.revision)
    a.out.mkdir(parents=True, exist_ok=True)

    def lim(rows):
        if not a.limit:
            return rows
        seen, out = {}, []
        for r in rows:
            k = (r["lang"], r.get("bench", ""))
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= a.limit:
                out.append(r)
        return out

    bos = ref_prefix(tok)
    stats = {}
    if want("ref"):
        tmp = a.out / (a.ref_name + ".tmp")
        with open(tmp, "w") as f:
            rows = lim(load(a.data / "ref_text.jsonl"))
            for r in rows:
                ids = bos + tok(r["text"], add_special_tokens=False)["input_ids"]
                f.write(json.dumps({"id": r["id"], "lang": r["lang"], "doc_id": r["doc_id"], "chars": len(r["text"]),
                                    "ids": ids}) + "\n")
        tmp.replace(a.out / a.ref_name)
        stats["ref"] = len(rows)
    if only and not only - {"ref"}:
        info = {"base": a.base, "revision": a.revision, "bos": bos, "ref_name": a.ref_name, **stats}
        print(json.dumps(info))
        (a.out / f"prepare_{Path(a.ref_name).stem}.json").write_text(json.dumps(info))
        return
    with open(a.out / "chat.jsonl", "w") as f:
        rows = lim(load(a.data / "chat_prompts.jsonl"))
        for r in rows:
            f.write(json.dumps({"id": r["id"], "lang": r["lang"], "kind": r["kind"], "ids": chat_ids(tok, r["prompt"])}) + "\n")
        stats["chat"] = len(rows)
    with open(a.out / "mc.jsonl", "w") as f:
        rows = lim(load(a.data / "mc.jsonl"))
        for r in rows:
            f.write(json.dumps({"id": r["id"], "lang": r["lang"], "bench": r["bench"], "item": r["item"],
                                "answer": r["answer"], "ids": chat_ids(tok, mc_text(r))}) + "\n")
        stats["mc"] = len(rows)
    with open(a.out / "mgsm.jsonl", "w") as f:
        rows = lim(load(a.data / "mgsm.jsonl"))
        for r in rows:
            f.write(json.dumps({"id": r["id"], "lang": r["lang"], "item": r["item"], "answer_number": r["answer_number"],
                                "ids": chat_ids(tok, r["question"] + MGSM_SUFFIX)}) + "\n")
        stats["mgsm"] = len(rows)
    letters = {}
    for L in "ABCD":
        cands = set()
        for s in (L, " " + L):
            ids = tok(s, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                cands.add(int(ids[0]))
        letters[L] = sorted(cands)
    (a.out / "letters.json").write_text(json.dumps(letters))
    # one example of each template, decoded, for the log
    ex = load(a.out / "mc.jsonl")[0]["ids"]
    print("MC template tail:", repr(tok.decode(ex[-40:])))
    print(json.dumps({"base": a.base, "revision": a.revision, "bos": bos, "letters": letters, **stats}))
    (a.out / "prepare.json").write_text(json.dumps({"base": a.base, "revision": a.revision, "bos": bos, **stats}))


if __name__ == "__main__":
    main()
