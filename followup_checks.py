"""Launch-time assertions for run_followup.sh (CPU only, seconds). Each subcommand prints one line starting with
CHECK_OK or CHECK_FAIL and exits 0 (ok), 2 (failed: the caller decides what to do), or 3 (input missing).

  samples       work/<base>/samples.jsonl is the run-1 sample set: same ids, and len(ids) - prompt_len equals the
                response-token count stored in results/<base>-bf16/score.parquet for every sample
  regen         compare a rescored BF16 run on regenerated samples with run 1's per-sequence BF16 log-probs
  refbos        ref_bos.jsonl = expected prefix + the run-1 ref.jsonl ids, document by document
  refbos-nll    BF16 NLL on the BOS-corrected documents is in a sane range (run 1 without BOS: 6.91 nats/token)
  log           the vLLM log of one unit shows the configuration the unit is meant to test (KV dtype, Marlin, BF16)
  refchat       ref_chat.jsonl = the format's chat-template prefix + the run-1 ref.jsonl ids, document by document,
                with scoring starting at the first document token (follow-up 2, refchat.py)
  refchat-rule  a BF16 score_refchat.parquet passes the pre-registered validity rule (refchat.RULE: NLL <= 4.5,
                late/early <= 0.85, no rising position bucket)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def done(ok, msg, code_fail=2):
    print(("CHECK_OK " if ok else "CHECK_FAIL ") + msg, flush=True)
    sys.exit(0 if ok else code_fail)


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def own_counts(score_parquet):
    s = pd.read_parquet(score_parquet, columns=["id", "set", "logprobs"])
    s = s[s.set == "own"]
    lp = [np.asarray(x, float) for x in s.logprobs]
    return pd.DataFrame({"n": [int(np.isfinite(x).sum()) for x in lp], "slp": [float(np.nansum(x)) for x in lp],
                         "len": [len(x) for x in lp]}, index=s.id.values)


def cmd_samples(a):
    f = a.work / "samples.jsonl"
    if not f.exists():
        done(False, f"{f} missing", 3)
    ref = own_counts(a.ref_score)
    rows = load(f)
    got = pd.Series({r["id"]: len(r["ids"]) - r["prompt_len"] for r in rows})
    if set(got.index) != set(ref.index):
        done(False, f"{f}: {len(got)} samples, ids differ from run 1's {len(ref)}")
    bad = int((got.loc[ref.index].values != ref["len"].values).sum())
    done(bad == 0, f"{f}: {len(got)} samples, {bad} with a response length different from run 1's BF16 scores")


def cmd_regen(a):
    old, new = own_counts(a.ref_score), own_counts(a.new_score)
    common = old.index.intersection(new.index)
    o, n = old.loc[common], new.loc[common]
    # same tokens <=> same length and a log-prob sum within numerical noise (different tokens move the sum by O(n))
    same = (o.n.values == n.n.values) & (np.abs(o.slp.values - n.slp.values) <= 0.02 * np.maximum(o.n.values, 1))
    frac = float(same.mean()) if len(common) else 0.0
    rep = {"samples": len(old), "compared": int(len(common)), "identical": int(same.sum()), "fraction": frac,
           "max_abs_sum_diff_identical": float(np.abs(o.slp.values - n.slp.values)[same].max()) if same.any() else None}
    a.out.write_text(json.dumps(rep, indent=1))
    done(frac == 1.0, f"regenerated samples: {rep['identical']}/{rep['samples']} identical to run 1 ({a.out})")


def cmd_refbos(a):
    new = load(a.work / "ref_bos.jsonl")
    prefix = json.loads(a.prefix)
    head = {tuple(r["ids"][:len(prefix)]) for r in new}
    if head != {tuple(prefix)}:
        done(False, f"ref_bos.jsonl: document prefixes {sorted(head)[:3]} != {prefix}")
    old_f = a.work / "ref.jsonl"
    if not old_f.exists():
        done(True, f"ref_bos.jsonl: {len(new)} documents start with {prefix} (run-1 ref.jsonl absent, body not compared)")
    old = {r["id"]: r["ids"] for r in load(old_f)}
    if set(old) != {r["id"] for r in new}:
        done(False, "ref_bos.jsonl and run-1 ref.jsonl hold different documents")
    # run 1 prepended nothing (qb.log: "bos": [] for both bases), so the body must equal the run-1 ids exactly
    bad = [r["id"] for r in new if r["ids"][len(prefix):] != old[r["id"]]]
    done(not bad, f"ref_bos.jsonl: {len(new)} documents = {prefix} + run-1 ids; {len(bad)} differ {bad[:3]}")


def cmd_refbos_nll(a):
    s = pd.read_parquet(a.score)
    s = s[s.set == "ref"]
    lp = np.concatenate([np.asarray(x, float) for x in s.logprobs])
    first = np.array([x[0] for x in s.logprobs if len(x)])
    nll, f1 = float(-np.nanmean(lp)), float(-np.nanmean(first))
    done(nll <= a.max_nll and f1 <= a.max_first,
         f"{a.score}: NLL {nll:.3f} nats/token (max {a.max_nll}), first token {f1:.2f} (max {a.max_first})")


def cmd_refchat(a):
    f, m = a.work / "ref_chat.jsonl", a.work / "ref_chat.json"
    if not (f.exists() and m.exists() and (a.work / "ref.jsonl").exists()):
        done(False, f"{f}, {m.name} or run-1 ref.jsonl missing", 3)
    meta = json.loads(m.read_text())
    pre, ds = meta["prefix"], meta["doc_start"]
    if a.format and meta["format"] != a.format:
        done(False, f"ref_chat.jsonl is in format {meta['format']}, expected {a.format}")
    old = {r["id"]: r["ids"] for r in load(a.work / "ref.jsonl")}
    new = load(f)
    if set(old) != {r["id"] for r in new} or len(new) != len(old):
        done(False, "ref_chat.jsonl and run-1 ref.jsonl hold different documents")
    bad = [r["id"] for r in new if r["ids"][:len(pre)] != pre or r["ids"][len(pre):] != old[r["id"]]
           or r["start"] != len(pre) + ds]
    done(not bad, f"ref_chat.jsonl [{meta['format']}]: {len(new)} documents = prefix ({len(pre)} ids) + run-1 ids, "
                  f"scored from document token {ds}; {len(bad)} differ {bad[:3]}")


def cmd_refchat_rule(a):
    import refchat as RC
    if not a.score.exists():
        done(False, f"{a.score} missing", 3)
    st = RC.stats_from_parquet(a.score, first_pos=a.first_pos)
    ok, why = RC.rule(st)
    done(ok, f"{a.score}: {RC.fmt_stats(st)}; rule {'passed' if ok else 'FAILED: ' + '; '.join(why['fails'])}")


LOG_RULES = {
    # name: (patterns that must occur, patterns that must not)
    "kvbf16": ([r"Initializing a V1 LLM engine .*kv_cache_dtype=bfloat16"],
               [r"data type to store kv cache", r"kv_cache_dtype=torch\.float8", r"KV cache scaling factor",
                r"kv_cache_dtype=fp8"]),
    "w4a16": ([r"Weight-only FP4 compression will be used leveraging the Marlin kernel"],
              [r"FlashInferCutlassNvFp4LinearKernel", r"CutlassNvFp4LinearKernel for NVFP4",
               r"Using (?!MARLIN)\w+ NvFp4 MoE"]),
    "bf16model": ([r"Initializing a V1 LLM engine .*quantization=None"], [r"NvFp4", r"quantization=compressed"]),
}


def cmd_log(a):
    txt = a.log.read_text(errors="replace") if a.log.exists() else ""
    if not txt:
        done(False, f"{a.log} missing or empty", 3)
    need, forbid = LOG_RULES[a.kind]
    miss = [p for p in need if not re.search(p, txt)]
    hit = [p for p in forbid if re.search(p, txt)]
    done(not miss and not hit, f"{a.log.name} [{a.kind}]: missing {miss}, forbidden present {hit}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("samples"); p.add_argument("--work", type=Path, required=True)
    p.add_argument("--ref-score", type=Path, required=True)
    p = sub.add_parser("regen"); p.add_argument("--ref-score", type=Path, required=True)
    p.add_argument("--new-score", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("refbos"); p.add_argument("--work", type=Path, required=True)
    p.add_argument("--prefix", required=True, help="JSON list, e.g. [2]")
    p = sub.add_parser("refbos-nll"); p.add_argument("--score", type=Path, required=True)
    p.add_argument("--max-nll", type=float, default=4.5); p.add_argument("--max-first", type=float, default=12.0)
    p = sub.add_parser("refchat"); p.add_argument("--work", type=Path, required=True); p.add_argument("--format")
    p = sub.add_parser("refchat-rule"); p.add_argument("--score", type=Path, required=True)
    p.add_argument("--first-pos", type=int, default=0, help="document position of the first scored token")
    p = sub.add_parser("log"); p.add_argument("--log", type=Path, required=True)
    p.add_argument("--kind", choices=sorted(LOG_RULES), required=True)
    a = ap.parse_args()
    {"samples": cmd_samples, "regen": cmd_regen, "refbos": cmd_refbos, "refbos-nll": cmd_refbos_nll,
     "log": cmd_log, "refchat": cmd_refchat, "refchat-rule": cmd_refchat_rule}[a.cmd](a)


if __name__ == "__main__":
    main()
