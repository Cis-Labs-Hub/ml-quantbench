"""Chat-wrapped reference documents (follow-up 2: reference text in the chat template).

With <bos> + raw text, Gemma 4 26B-A4B-it BF16 scores the WMT24++ reference documents at 10.43 nats/token, flat over
position (vLLM and llama.cpp agree), so raw text is not a valid probe for that checkpoint. This module wraps each
run-1 document (work/<base>/ref.jsonl, token ids unchanged) in the model's own chat template and scores only the
document's tokens. Shared by diag_gemma_ref.py (format selection on 60 documents), run_followup.sh (stage refchat),
followup_checks.py and analyze.py (the validity rule).

Formats (prefix ids come from the tokenizer's chat template, never hand-written turn tokens):
  raw          run 1: the document alone; its first token has no context and is not scored         (diagnostic only)
  bos          [bos] + document (the follow-up's stage bos)                                         (diagnostic only)
  reply        (a) the document as the model's reply to a neutral user turn: the generation prompt
               apply_chat_template([user NEUTRAL_USER], add_generation_prompt=True, enable_thinking=False), i.e. the
               exact prefix under which the model produced (and we scored) its own samples. Gemma 4:
               <bos><|turn>user\\nWrite a short text.<turn|>\\n<|turn>model\\n<|channel>thought\\n<channel|>
  reply_empty  (b) the same after an empty user turn (the template renders it: <|turn>user\\n<turn|>\\n)
  quoted       (c) the document inside the user turn after QUOTE_PREFIX; prefix = the rendered template up to the
               document, tokenized on its own
  reply_hist   the document as a model turn in conversation-history form (no empty thought channel; Gemma's
               template only emits that channel in the generation prompt)                         (diagnostic only)
Pre-registered order for stage refchat: ORDER = reply, reply_empty, quoted.

Token identity. The wrapped sequence is always prefix_ids + run-1 document ids (lists concatenated, the document is
never re-tokenized inside the rendered string), so every scored token pairs with run 1 and between checkpoints.
`boundary_report` measures where a natural tokenization of the rendered string would differ (BPE merging across the
prefix/document boundary; the template's `| trim` of user content); those documents are kept with run-1 ids and
counted. For reply / reply_empty the prefix ends in a special token (<channel|> for Gemma), so no merge is possible.

Validity rule (RULE, pre-registered before any wrapped-format result): on BF16 document tokens,
  1. pooled NLL <= 4.5 nats/token (Qwen3.8 BF16 raw 2.31; Gemma raw 6.91, bos 10.43);
  2. context helps: NLL over document positions >= 16 <= 0.85 x NLL over positions 4-15
     (Qwen raw 2.39 / 3.27 = 0.73; Gemma bos ~10.3 / 10.85 = 0.95);
  3. no bucket of [0,4) [4,16) [16,64) [64,inf) with >= 50 tokens exceeds the previous one by more than 0.10 nats.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEUTRAL_USER = "Write a short text."
QUOTE_PREFIX = "Here is a text:\n\n"
SENTINEL = "⁣QBDOC⁣"          # invisible separator: never in the data, never merges with template text
ORDER = ("reply", "reply_empty", "quoted")
DIAG_FORMATS = ("raw", "bos", "reply", "reply_empty", "quoted", "reply_hist")
BUCKETS = ((0, 4), (4, 16), (16, 64), (64, None))
RULE = {"max_nll": 4.5, "max_late_over_early": 0.85, "mono_tol": 0.10, "min_bucket_tokens": 50}


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _ids(out):
    if isinstance(out, dict) or hasattr(out, "input_ids"):
        out = out["input_ids"]
    return list(map(int, out))


def render(tok, msgs, gen):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)


def _prefix_before_sentinel(tok, msgs):
    s = render(tok, msgs, False)
    if s.count(SENTINEL) != 1:
        raise ValueError(f"template did not render the document placeholder exactly once: {s!r}")
    text = s.split(SENTINEL)[0]
    return text, _ids(tok(text, add_special_tokens=False)["input_ids"])


def prefix(tok, fmt):
    """(prefix_ids, prefix_text, start offset into the document) for a format. Raises ValueError if the model's
    template cannot render the format (e.g. Qwen3.8 has no model-only turn)."""
    if fmt == "raw":
        return [], "", 1
    if fmt == "bos":
        if tok.bos_token_id is None:
            raise ValueError("tokenizer has no BOS token")
        return [int(tok.bos_token_id)], tok.bos_token, 0
    if fmt in ("reply", "reply_empty"):
        msgs = [{"role": "user", "content": NEUTRAL_USER if fmt == "reply" else ""}]
        try:
            ids = _ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            ids = _ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
        return ids, render(tok, msgs, True), 0
    if fmt == "quoted":
        text, ids = _prefix_before_sentinel(tok, [{"role": "user", "content": QUOTE_PREFIX + SENTINEL}])
        return ids, text, 0
    if fmt == "reply_hist":
        text, ids = _prefix_before_sentinel(tok, [{"role": "user", "content": NEUTRAL_USER},
                                                  {"role": "assistant", "content": SENTINEL}])
        return ids, text, 0
    raise ValueError(f"unknown format {fmt}")


def wrap(pre, doc_ids, doc_start):
    """Sequence row fields: scoring starts at the document's token `doc_start` (1 for raw: no context)."""
    return {"ids": list(pre) + list(doc_ids), "start": len(pre) + doc_start, "doc_offset": len(pre)}


def boundary_report(tok, fmt, pre_ids, pre_text, docs):
    """How many documents a natural tokenization of the rendered text would tokenize differently from
    prefix_ids + run-1 ids. docs: [(doc_ids, text)]. Also counts documents the template would alter (trim)."""
    merged, trimmed, ex = 0, 0, []
    for ids, text in docs:
        if fmt == "quoted" and text != text.strip():
            trimmed += 1
        nat = _ids(tok(pre_text + text, add_special_tokens=False)["input_ids"])
        if nat != list(pre_ids) + list(ids):
            merged += 1
            if len(ex) < 3:
                k = next((i for i, (a, b) in enumerate(zip(nat, list(pre_ids) + list(ids))) if a != b), None)
                ex.append({"first_diff": k, "prefix_len": len(pre_ids), "text_head": text[:30]})
    return {"docs": len(docs), "tokenize_differently": merged, "template_trims": trimmed, "examples": ex}


# ------------------------------------------------------------------------------------------- statistics and rule
def bucket_of(p):
    for i, (lo, hi) in enumerate(BUCKETS):
        if p >= lo and (hi is None or p < hi):
            return i
    return len(BUCKETS) - 1


def position_stats(seqs):
    """seqs: iterable of (lang, logprobs, first_doc_pos[, top1 flags]). NLL pooled, by position bucket, early/late,
    per language, top-1 share. NaN log-probs (token outside vLLM's returned set) are counted and excluded."""
    s = np.zeros(len(BUCKETS)); n = np.zeros(len(BUCKETS))
    lang_s, lang_n, top, nt, nan = {}, {}, 0, 0, 0
    early, late = [0.0, 0], [0.0, 0]
    for row in seqs:
        lang, lp, p0 = row[0], np.asarray(row[1], float), int(row[2])
        t1 = np.asarray(row[3], bool) if len(row) > 3 and row[3] is not None else None
        ok = np.isfinite(lp)
        nan += int((~ok).sum())
        pos = p0 + np.arange(len(lp))
        for i in range(len(BUCKETS)):
            lo, hi = BUCKETS[i]
            m = ok & (pos >= lo) & ((pos < hi) if hi is not None else True)
            s[i] += -lp[m].sum(); n[i] += m.sum()
        m = ok & (pos >= 4) & (pos < 16); early[0] += -lp[m].sum(); early[1] += int(m.sum())
        m = ok & (pos >= 16); late[0] += -lp[m].sum(); late[1] += int(m.sum())
        lang_s[lang] = lang_s.get(lang, 0.0) - lp[ok].sum(); lang_n[lang] = lang_n.get(lang, 0) + int(ok.sum())
        if t1 is not None:
            top += int(t1[ok].sum()); nt += int(ok.sum())
    div = lambda a, b: float(a / b) if b else math.nan
    return {"nll": div(s.sum(), n.sum()), "tokens": int(n.sum()), "nan_tokens": nan,
            "buckets": [{"range": f"{lo}-{'' if hi is None else hi}", "nll": div(s[i], n[i]), "n": int(n[i])}
                        for i, (lo, hi) in enumerate(BUCKETS)],
            "early_4_16": div(*early), "late_16_plus": div(*late),
            "top1": div(top, nt) if nt else math.nan,
            "by_lang": {l: div(lang_s[l], lang_n[l]) for l in sorted(lang_s)}}


def rule(st, r=RULE):
    """Apply the pre-registered validity rule to position_stats output -> (ok, reasons)."""
    why = []
    if not (st["nll"] <= r["max_nll"]):
        why.append(f"NLL {st['nll']:.3f} > {r['max_nll']}")
    ratio = st["late_16_plus"] / st["early_4_16"] if st["early_4_16"] and np.isfinite(st["early_4_16"]) else math.nan
    if not (ratio <= r["max_late_over_early"]):
        why.append(f"late/early {ratio:.3f} > {r['max_late_over_early']} (context does not help enough)")
    prev = None
    for b in st["buckets"]:
        if b["n"] < r["min_bucket_tokens"] or not np.isfinite(b["nll"]):
            continue
        if prev is not None and b["nll"] > prev[1] + r["mono_tol"]:
            why.append(f"bucket {b['range']} {b['nll']:.2f} > bucket {prev[0]} {prev[1]:.2f} + {r['mono_tol']}")
        prev = (b["range"], b["nll"])
    return not why, {"late_over_early": ratio, "fails": why}


def stats_from_parquet(path, first_pos=0, set_="ref"):
    import pandas as pd
    s = pd.read_parquet(path, columns=["lang", "set", "logprobs", "top1"])
    s = s[s.set == set_]
    return position_stats((l, lp, first_pos, t) for l, lp, t in zip(s.lang, s.logprobs, s.top1))


def fmt_stats(st):
    b = " ".join(f"{x['nll']:.2f}" for x in st["buckets"])
    return f"NLL {st['nll']:.3f} top-1 {st['top1']:.3f} by position [{b}] late/early {st['late_16_plus'] / st['early_4_16']:.3f}" \
        if st["early_4_16"] else f"NLL {st['nll']:.3f}"


# ------------------------------------------------------------------------------------------------------- CLI
def cmd_prepare(a):
    """work/<base>/ref_chat.jsonl (+ ref_chat.json) in one format, from run-1 ref.jsonl ids."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base, revision=a.revision)
    meta_f = a.work / "ref_chat.json"
    if meta_f.exists() and (a.work / "ref_chat.jsonl").exists():
        old = json.loads(meta_f.read_text())
        if old.get("format") == a.format:
            print(f"[refchat] {a.work}/ref_chat.jsonl already in format {a.format}")
            return 0
        busy = sorted(str(p) for p in a.results.glob(f"{a.base_key}-*/score_refchat.parquet")) if a.results else []
        if busy:
            raise SystemExit(f"refusing to switch ref_chat.jsonl from {old.get('format')} to {a.format}: scores in "
                             f"the old format exist ({busy[:2]}); rename them *.rejected.parquet first")
    run1 = load(a.work / "ref.jsonl")
    texts = {r["id"]: r["text"] for r in load(a.data / "ref_text.jsonl")}
    pre, pre_text, doc_start = prefix(tok, a.format)
    bad = [r["id"] for r in run1 if _ids(tok(texts[r["id"]], add_special_tokens=False)["input_ids"]) != r["ids"]]
    if bad:
        raise SystemExit(f"tokenizer no longer reproduces the run-1 ids for {len(bad)} documents {bad[:3]}")
    br = boundary_report(tok, a.format, pre, pre_text, [(r["ids"], texts[r["id"]]) for r in run1])
    tmp = a.work / "ref_chat.jsonl.tmp"
    with open(tmp, "w") as f:
        for r in run1:
            w = wrap(pre, r["ids"], doc_start)
            f.write(json.dumps({"id": r["id"], "lang": r["lang"], "doc_id": r.get("doc_id"),
                                "chars": r.get("chars", len(texts[r["id"]])), **w}) + "\n")
    tmp.replace(a.work / "ref_chat.jsonl")
    info = {"format": a.format, "base": a.base, "revision": a.revision, "prefix": pre, "prefix_text": pre_text,
            "doc_start": doc_start, "docs": len(run1), "boundary": br, "neutral_user": NEUTRAL_USER,
            "quote_prefix": QUOTE_PREFIX, "rule": RULE}
    meta_f.write_text(json.dumps(info, indent=1))
    print(f"[refchat] wrote {len(run1)} documents in format {a.format}: prefix {pre} ({pre_text!r}); "
          f"boundary: {br['tokenize_differently']} would tokenize differently, {br['template_trims']} trimmed")
    return 0


def cmd_passing(a):
    """Space-separated formats of ORDER that passed the rule in the diagnostic, in pre-registered order."""
    d = json.loads(a.diag.read_text())
    print(" ".join(f for f in ORDER if d["formats"].get(f, {}).get("rule_ok")))
    return 0


def cmd_decide(a):
    d = json.loads(a.diag.read_text()) if a.diag and a.diag.exists() else {}
    rec = {"verdict": a.verdict, "format": a.format or None, "rule": RULE, "order": list(ORDER),
           "diag_passing": [f for f in ORDER if d.get("formats", {}).get(f, {}).get("rule_ok")],
           "rejected_on_full_set": [x for x in (a.rejected or "").split() if x]}
    if a.score and a.score.exists():
        st = stats_from_parquet(a.score)
        ok, why = rule(st)
        rec["bf16_full_set"] = {**st, "rule_ok": ok, **why}
    a.out.write_text(json.dumps(rec, indent=1))
    print(f"[refchat] decision: {rec['verdict']} format={rec['format']} -> {a.out}")
    return 0


def cmd_confirmed(a):
    """Print the confirmed format of a decision file (nothing if none)."""
    if a.decision.exists():
        d = json.loads(a.decision.read_text())
        if d.get("verdict") == "confirmed" and d.get("format"):
            print(d["format"])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--base", required=True); p.add_argument("--revision")
    p.add_argument("--work", type=Path, required=True); p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--format", required=True, choices=DIAG_FORMATS)
    p.add_argument("--results", type=Path, help="refuse a format switch while scores in the old format exist")
    p.add_argument("--base-key", default="gemma4", help="variant name prefix for --results")
    p = sub.add_parser("passing"); p.add_argument("--diag", type=Path, required=True)
    p = sub.add_parser("decide"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verdict", required=True, choices=["confirmed", "not_measurable"])
    p.add_argument("--format", default=""); p.add_argument("--diag", type=Path); p.add_argument("--score", type=Path)
    p.add_argument("--rejected", default="")
    p = sub.add_parser("confirmed"); p.add_argument("--decision", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"prepare": cmd_prepare, "passing": cmd_passing, "decide": cmd_decide, "confirmed": cmd_confirmed}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
