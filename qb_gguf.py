"""Run one GGUF checkpoint through the ML-QuantBench stages with llama.cpp (b12864), writing the same files as
qb_vllm.py so analyze.py treats both runtimes alike. GGUF quants are compared with the BF16 GGUF from the same repo
run through the same code (engine effects cancel); the KL texts are the BF16 vLLM samples (work/samples.jsonl).

  python qb_gguf.py --repo unsloth/Qwen3.8-27B-GGUF --revision REV --file "Qwen3.8-27B-UD-Q4_K_XL.gguf" \
      --name qwen38-unsloth-udq4kxl --work work/qwen38 --out results/qwen38-unsloth-udq4kxl --tokenizer Qwen/Qwen3.8-27B

  score, mc   gguf/score (libllama; teacher-forced log-probs, top-1 flags; top-20 first-answer-token log-probs)
  mgsm,       llama-server with 32 parallel slots, greedy (temperature 0), prompts sent as token ids
  fidelity
A vocabulary check runs first: the pieces llama.cpp produces for 400 token ids must match the HF tokenizer's.
  score_refbos  follow-up: work/ref_bos.jsonl (corrected BOS prefix) -> score_refbos.parquet (as in qb_vllm.py)
  score_refchat follow-up 2: work/ref_chat.jsonl (documents inside the chat template) -> score_refchat.parquet
--sets restricts the score stage to "own" or "ref".
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qb_vllm import REF_STAGES, load, parse_answer, score_seqs, update_meta, write_parquet  # noqa: E402

LLAMA = Path(os.environ.get("LLAMA_DIR", str(HERE / "llama.cpp")))       # gguf/build.sh builds it here
SCORE = Path(os.environ.get("QB_SCORE", str(LLAMA / "score")))
SERVER = LLAMA / "build" / "bin" / "llama-server"


def gguf_path(repo, rev, pattern):
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(repo, revision=rev, allow_patterns=[pattern], local_files_only=True))
    files = sorted(p for p in root.rglob("*.gguf") if fnmatch.fnmatch(str(p.relative_to(root)), pattern))
    if not files:
        raise SystemExit(f"no file matching {pattern} in {root}")
    return files[0]  # split models: llama.cpp loads the other shards from -00001-of-0000N


def run_score(model, rows, out_tsv, n_ctx=8192, n_batch=4096, n_seq=16):
    inp = out_tsv.with_suffix(".in.tsv")
    with open(inp, "w") as f:
        for r in rows:
            f.write(f"{r['id']}\t{r['start']}\t{r['mode']}\t{' '.join(map(str, r['ids']))}\n")
    t = time.time()
    subprocess.run([str(SCORE), str(model), str(inp), str(out_tsv), str(n_ctx), str(n_batch), str(n_seq)], check=True,
                   env={**os.environ, "OMP_NUM_THREADS": str(os.cpu_count())})
    print(f"[gguf] score {len(rows)} seqs in {time.time() - t:.0f}s", flush=True)
    res = {}
    with open(out_tsv) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            res[parts[0]] = parts[1:]
    inp.unlink()
    return res


def vocab_check(model, work, tokenizer):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)
    ids = []
    for r in load(work / "chat.jsonl")[:40] + load(work / "ref.jsonl")[:40]:
        ids += r["ids"][:10]
    ids = sorted(set(ids))[:400]
    res = run_score(model, [{"id": "v", "start": 0, "mode": "v", "ids": ids}], work / "vocab_check.tsv")
    pieces = res["v"][1].split("|")
    def unesc(p):
        return bytes(p, "latin-1").decode("unicode_escape").encode("latin-1").decode("utf-8", "replace")
    bad = []
    special = set(getattr(tok, "all_special_ids", []) or [])
    for i, p in zip(ids, pieces):
        if i in special:  # control tokens (e.g. Gemma <bos>) render differently in llama.cpp; not a vocab mismatch
            continue
        hf = tok.decode([i])
        mine = unesc(p)
        if "�" in hf or "�" in mine:
            continue
        if hf != mine:
            bad.append((i, hf, mine))
    print(f"[gguf] vocab check: {len(ids)} ids, {len(bad)} mismatches {bad[:5]}", flush=True)
    if len(bad) > 2:
        raise SystemExit("GGUF vocabulary does not match the HF tokenizer")


def stage_score(model, work, out, sets=("ref", "own"), ref_file="ref.jsonl"):
    seqs = [dict(r, mode="s") for r in score_seqs(work, sets, ref_file)]
    res = run_score(model, seqs, out.with_suffix(".tsv"))
    rows = []
    for s in seqs:
        n, lps, bits = res[s["id"]]
        lp = [float(x) for x in lps.split()] if lps else []
        rows.append({"id": s["id"], "lang": s["lang"], "set": s["set"], "n_tok": len(lp), "chars": s.get("chars", 0),
                     "logprobs": lp, "top1": [b == "1" for b in bits]})
    write_parquet(rows, out)
    out.with_suffix(".tsv").unlink()


def stage_mc(model, work, out):
    items = load(work / "mc.jsonl")
    letters = json.loads((work / "letters.json").read_text())
    res = run_score(model, [dict(r, start=0, mode="m") for r in items], out.with_suffix(".tsv"))
    rows = []
    for r in items:
        top = [(int(a), float(b)) for a, b in (x.split(":") for x in res[r["id"]][1].split())]
        d = dict(top)
        lp = [max([d[i] for i in letters[L] if i in d], default=-math.inf) for L in "ABCD"]
        pred = max(range(4), key=lambda i: lp[i]) if any(math.isfinite(x) for x in lp) else -1
        fmt = any(top[0][0] in letters[L] for L in "ABCD")
        rows.append({"id": r["id"], "lang": r["lang"], "bench": r["bench"], "item": r["item"], "answer": r["answer"],
                     "pred": pred, "correct": pred == r["answer"], "format_ok": fmt, "lp": lp})
    write_parquet(rows, out)
    out.with_suffix(".tsv").unlink()


def finish_reason(d, n_predict):
    """vLLM-style finish reason from a llama-server /completion response (README.md, Controls: V13). Build b12864 reports
    "stop_type": "eos" | "word" | "limit" | "none" (tools/server/server-task.cpp, stop_type_to_str); older builds
    had stopped_eos / stopped_word / stopped_limit booleans. Run 1 read only stopped_eos, so every row said 'length'."""
    st = d.get("stop_type")
    if st is not None:
        return "stop" if st in ("eos", "word") else "length"
    if d.get("stopped_eos") or d.get("stopped_word"):
        return "stop"
    if d.get("stopped_limit"):
        return "length"
    return "length" if d.get("tokens_predicted", 0) >= n_predict else "stop"


class Server:
    def __init__(self, model, port=8091, parallel=32, ctx_per_slot=3072):
        self.url = f"http://127.0.0.1:{port}"
        self.log_path = Path(os.environ.get("LLAMA_SERVER_LOG", "llama_server.log"))
        self.log = open(self.log_path, "a")
        self.p = subprocess.Popen([str(SERVER), "-m", str(model), "-ngl", "999", "--port", str(port), "--parallel",
                                   str(parallel), "-c", str(parallel * ctx_per_slot), "-kvu", "--no-webui",
                                   "-b", "4096", "-ub", "1024"], stdout=self.log, stderr=self.log)
        for _ in range(600):
            try:
                if json.loads(urllib.request.urlopen(self.url + "/health", timeout=2).read()).get("status") == "ok":
                    return
            except Exception:
                pass
            if self.p.poll() is not None:
                raise SystemExit(f"llama-server exited; see {self.log_path}")
            time.sleep(2)
        raise SystemExit("llama-server did not become healthy")

    def complete(self, ids, n_predict):
        body = json.dumps({"prompt": ids, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "cache_prompt": False,
                           "seed": 0}).encode()
        req = urllib.request.Request(self.url + "/completion", data=body, headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
                return d.get("content", ""), d.get("tokens_predicted", 0), finish_reason(d, n_predict)
            except Exception as e:
                err = e
                time.sleep(5)
        raise err

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(30)
        except Exception:
            self.p.kill()


def generate(server, items, n_predict, workers=32):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda r: server.complete(r["ids"], n_predict), items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--file", required=True, help="glob of the GGUF file within the repo")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", default="score,mc,mgsm,fidelity")
    ap.add_argument("--sets", default="ref,own", help="score stage: which sequence sets to score")
    a = ap.parse_args()
    a.sets = tuple(x for x in a.sets.split(",") if x)
    a.out.mkdir(parents=True, exist_ok=True)
    model = gguf_path(a.repo, a.revision, a.file)
    print(f"[gguf] {a.name}: {model}", flush=True)
    stages = [s for s in a.stages.split(",") if s != "sample" and not (a.out / f"{s}.parquet").exists()]
    timing = {}
    if stages:
        vocab_check(model, a.work, a.tokenizer)
    for s in [x for x in stages if x in ("score", "mc") or x in REF_STAGES]:
        t = time.time()
        if s == "score":
            stage_score(model, a.work, a.out / "score.parquet", a.sets)
        elif s in REF_STAGES:
            stage_score(model, a.work, a.out / f"{s}.parquet", ("ref",), REF_STAGES[s])
        else:
            stage_mc(model, a.work, a.out / "mc.parquet")
        timing[s] = round(time.time() - t, 1)
    gen = [x for x in stages if x in ("mgsm", "fidelity")]
    if gen:
        srv = Server(model)
        try:
            if "mgsm" in gen:
                t = time.time()
                items = load(a.work / "mgsm.jsonl")
                outs = generate(srv, items, 768)
                rows = []
                for r, (text, n, stop) in zip(items, outs):
                    p = parse_answer(text)
                    rows.append({"id": r["id"], "lang": r["lang"], "item": r["item"], "gold": r["answer_number"], "pred": p,
                                 "correct": p is not None and abs(p - r["answer_number"]) < 1e-6, "text": text, "finish": stop})
                write_parquet(rows, a.out / "mgsm.parquet")
                timing["mgsm"] = round(time.time() - t, 1)
            if "fidelity" in gen:
                t = time.time()
                chat = load(a.work / "chat.jsonl")
                outs = generate(srv, chat, 256)
                write_parquet([{"id": r["id"], "lang": r["lang"], "kind": r["kind"], "text": text, "n_tok": n}
                               for r, (text, n, stop) in zip(chat, outs)], a.out / "fidelity.parquet")
                timing["fidelity"] = round(time.time() - t, 1)
        finally:
            srv.close()
    meta = {"name": a.name, "model": a.repo, "revision": a.revision, "file": str(model.name), "runtime": "llama.cpp b12864",
            "timing": timing, "args": {k: str(v) for k, v in vars(a).items()}}
    update_meta(a.out, meta, a.work, own_scored="score" in stages and "own" in a.sets)
    print(f"[gguf] {a.name} done {timing}", flush=True)


if __name__ == "__main__":
    main()
