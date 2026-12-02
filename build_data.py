"""Build the ML-QuantBench evaluation sets (text only, pinned dataset revisions, deterministic selection).

Every set is content-matched across languages wherever the source is parallel, so per-language differences come from
the language, not from different content.

  file                 what                                                       source (licence)
  ref_text.jsonl       60 WMT24++ documents per language (human post-edited        google/wmt24pp (Apache-2.0)
                       reference translations; English = the English source)
  chat_prompts.jsonl   25 chat prompts per language; responses are sampled from     ML-SpecBench prompts + aya Dolly
                       the BF16 model and scored under each quant (KL estimate)     + WMT24++ (see THIRD_PARTY_NOTICES)
  mc.jsonl             multiple choice: Belebele (300/lang, all 30 languages),      facebook/belebele (CC-BY-SA-4.0),
                       Global-MMLU-Lite (400/lang, 13 languages), INCLUDE           CohereLabs/Global-MMLU-Lite (Apache-2.0),
                       (<=250/lang, 23 languages)                                   CohereLabs/include-base-44 (Apache-2.0)
  mgsm.jsonl           MGSM, 250 grade-school math problems x 11 languages          juletxara/mgsm (CC-BY-SA-4.0)

Evaluation only: none of these texts is used to calibrate or train anything.

The 20 ML-SpecBench languages reuse the ML-SpecBench prompt set (prompts.jsonl of the Cis-Labs/ML-SpecBench dataset,
or `python prompts.py` in the ml-specbench repository; sha256 7c144e94...). Pass it with --specbench-prompts.

Usage:  python build_data.py --out data --specbench-prompts prompts.jsonl            # writes the four files +
                                                                                     # data_stats.json (sha256 per file)
        python build_data.py --out data --specbench-prompts prompts.jsonl --check    # rebuild into a temp dir and
                                                                                     # compare sha256 with data_stats.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from langs import CODES, INFO, SPECBENCH  # noqa: E402

SEED = "mlquantbench-v1"
SOURCES = {
    "wmt": ("google/wmt24pp", "fd7405c06494bc66a57b25f55d217a72f96e60dc", "apache-2.0"),
    "belebele": ("facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b", "cc-by-sa-4.0"),
    "gmmlu": ("CohereLabs/Global-MMLU-Lite", "36c2fd756f19ccf13a9a96c8e53ccecc02192b8b", "apache-2.0"),
    "include": ("CohereLabs/include-base-44", "d2e1f6015f67a43c02a9a68db98e2298e2d6a660", "apache-2.0"),
    "mgsm": ("juletxara/mgsm", "b2f13d426afe3be8d69a7e739b36724db8b66bbc", "cc-by-sa-4.0"),
    "aya": ("CohereLabs/aya_evaluation_suite", "e69f652e99144bf9e5019caa6c940fa1e9a24ba3", "apache-2.0"),
}
N_DOCS, N_BELEBELE, N_INCLUDE = 60, 300, 250
N_DOLLY, N_TRANS = 15, 10  # chat prompts for the 10 non-SpecBench languages (25 per language in total)
SPECBENCH_PROMPTS = HERE / "data" / "specbench_prompts.jsonl"   # overridden by --specbench-prompts
SPECBENCH_SHA256 = "7c144e94462a6a7df2b296a5aef637bed57c63cbafa5f8388e07c1d792454af8"
TRANS_TEMPLATE = "Translate the following text from English into {tgt}. Reply with the translation only.\n\n{text}"
REPLY_IN = "\n\nReply in {name}."


def _h(x) -> str:
    return hashlib.sha1(f"{SEED}:{x}".encode()).hexdigest()


def _dl(key: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download
    repo, rev, _ = SOURCES[key]
    return hf_hub_download(repo, filename, repo_type="dataset", revision=rev, cache_dir=os.environ.get("QB_CACHE"))


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _src(key):
    repo, rev, lic = SOURCES[key]
    return {"source": repo, "source_revision": rev, "license": lic}


# ----------------------------------------------------------------------------- WMT24++
def wmt_tables():
    """{lang: {doc_id: [(segment_id, text)]}} for every non-English language, plus English from the en-de source side."""
    out, bad = {}, set()
    for l in CODES:
        pair = INFO[l]["wmt"] or "de_DE"
        rows = _jsonl(_dl("wmt", f"en-{pair}.jsonl"))
        for r in rows:
            if str(r["is_bad_source"]) == "True" or r["domain"] == "canary":
                bad.add(r["document_id"])
        doc = defaultdict(list)
        for r in rows:
            doc[r["document_id"]].append((int(r["segment_id"]), r["source"] if l == "en" else r["target"]))
        out[l] = {d: sorted(v) for d, v in doc.items()}
    return out, bad


def build_ref_text(tabs, bad):
    common = set.intersection(*(set(t) for t in tabs.values())) - bad
    en = tabs["en"]
    ok = [d for d in common if 300 <= sum(len(t) for _, t in en[d]) <= 3000
          and all(len(tabs[l][d]) == len(en[d]) for l in CODES)]
    ok.sort(key=_h)
    docs = ok[:N_DOCS]
    rows = []
    for l in CODES:
        for d in docs:
            text = "\n".join(t for _, t in tabs[l][d]).strip()
            rows.append({"id": f"{l}-ref-{d}", "lang": l, "doc_id": d, "text": text, **_src("wmt")})
    return rows, set(docs)


# ----------------------------------------------------------------------------- chat prompts
def build_chat(tabs, used_docs):
    rows = []
    got = hashlib.sha256(Path(SPECBENCH_PROMPTS).read_bytes()).hexdigest()
    if got != SPECBENCH_SHA256:
        sys.exit(f"{SPECBENCH_PROMPTS}: sha256 {got} is not the ML-SpecBench prompt set ({SPECBENCH_SHA256})")
    sb = [r for r in _jsonl(SPECBENCH_PROMPTS) if r["lang"] in SPECBENCH]
    for r in sb:
        rows.append({"id": f"{r['lang']}-chat-{r['id']}", "lang": r["lang"], "kind": r["kind"], "prompt": r["prompt"],
                     "source": r["source"], "source_id": r["source_id"], "source_revision": r["source_revision"],
                     "license": r["license"], "note": "ML-SpecBench prompt set v1"})
    import pandas as pd
    mt = pd.read_parquet(_dl("aya", "dolly_machine_translated/test-00000-of-00001.parquet"))
    en_dolly = mt[mt.language == "eng"].drop_duplicates("source_id").set_index("source_id")
    extra = [l for l in CODES if l not in SPECBENCH]
    frames = {l: mt[mt.language == INFO[l]["aya"]].drop_duplicates("source_id").set_index("source_id") for l in extra}
    have = [l for l in extra if len(frames[l])]
    common = set(en_dolly.index).intersection(*(set(frames[l].index) for l in have))
    ok = sorted((s for s in common if 25 <= len(en_dolly.loc[s, "inputs"]) <= 600), key=_h)[:N_DOLLY]
    en = tabs["en"]
    seg_pool = sorted(((d, s, t) for d, segs in en.items() if d not in used_docs for s, t in segs
                       if 80 <= len(t) <= 400), key=lambda x: _h(f"{x[0]}:{x[1]}"))
    for l in extra:
        name = INFO[l]["name"]
        for s in ok:
            if l in have:
                prompt, note = frames[l].loc[s, "inputs"], "aya dolly_machine_translated (NLLB MT)"
            else:  # no Dolly translation for this language: English prompt + reply-in instruction
                prompt, note = en_dolly.loc[s, "inputs"] + REPLY_IN.format(name=name), "English Dolly prompt + reply-in"
            rows.append({"id": f"{l}-chat-dolly-{s}", "lang": l, "kind": "instruct", "prompt": prompt,
                         "source": "CohereLabs/aya_evaluation_suite:dolly", "source_id": str(s),
                         "source_revision": SOURCES["aya"][1], "license": "apache-2.0", "note": note})
        tgt_segs = {(d, sid): t for d, segs in tabs[l].items() for sid, t in segs}
        n = 0
        for d, sid, t in seg_pool:
            if (d, sid) not in tgt_segs:
                continue
            rows.append({"id": f"{l}-chat-trans-{d}-{sid}", "lang": l, "kind": "translation",
                         "prompt": TRANS_TEMPLATE.format(tgt=name, text=t), "source": "google/wmt24pp",
                         "source_id": f"{d}:{sid}", "source_revision": SOURCES["wmt"][1], "license": "apache-2.0",
                         "note": "English source segment, document not in ref_text"})
            n += 1
            if n == N_TRANS:
                break
    return rows


# ----------------------------------------------------------------------------- multiple choice
def build_mc():
    rows = []
    # Belebele: parallel across languages; key = (link, question_number)
    bel = {l: _jsonl(_dl("belebele", f"data/{INFO[l]['belebele']}.jsonl")) for l in CODES}
    keys = sorted({(r["link"], r["question_number"]) for r in bel["en"]}, key=lambda k: _h(f"bel:{k}"))
    common = set.intersection(*({(r["link"], r["question_number"]) for r in v} for v in bel.values()))
    pick = [k for k in keys if k in common][:N_BELEBELE]
    pset = set(pick)
    for l in CODES:
        for r in bel[l]:
            k = (r["link"], r["question_number"])
            if k not in pset:
                continue
            rows.append({"id": f"{l}-belebele-{_h(f'bel:{k}')[:12]}", "lang": l, "bench": "belebele",
                         "item": _h(f"bel:{k}")[:12], "context": r["flores_passage"], "question": r["question"],
                         "options": [r[f"mc_answer{i}"] for i in range(1, 5)], "answer": int(r["correct_answer_num"]) - 1,
                         **_src("belebele")})
    import pandas as pd
    for l in CODES:
        g = INFO[l]["gmmlu"]
        if not g:
            continue
        df = pd.read_parquet(_dl("gmmlu", f"{g}/test-00000-of-00001.parquet"))
        for r in df.itertuples():
            rows.append({"id": f"{l}-gmmlu-{r.sample_id}", "lang": l, "bench": "gmmlu_lite", "item": r.sample_id,
                         "context": "", "question": r.question,
                         "options": [r.option_a, r.option_b, r.option_c, r.option_d], "answer": "ABCD".index(r.answer),
                         "subset": r.cultural_sensitivity_label, **_src("gmmlu")})
    for l in CODES:
        inc = INFO[l]["include"]
        if not inc:
            continue
        df = pd.read_parquet(_dl("include", f"{inc}/test-00000-of-00001.parquet"))
        df = df.reset_index().rename(columns={"index": "row"})
        df["k"] = [_h(f"inc:{inc}:{i}") for i in df.row]
        df = df.sort_values("k").head(N_INCLUDE)
        for r in df.itertuples():
            rows.append({"id": f"{l}-include-{r.k[:12]}", "lang": l, "bench": "include", "item": r.k[:12], "context": "",
                         "question": r.question, "options": [r.option_a, r.option_b, r.option_c, r.option_d],
                         "answer": int(r.answer), "subset": r.domain, **_src("include")})
    return rows


def build_mgsm():
    import pandas as pd
    rows = []
    for l in CODES:
        m = INFO[l]["mgsm"]
        if not m:
            continue
        df = pd.read_parquet(_dl("mgsm", f"{m}/test-00000-of-00001.parquet"))
        for i, r in enumerate(df.itertuples()):
            rows.append({"id": f"{l}-mgsm-{i}", "lang": l, "item": str(i), "question": r.question,
                         "answer_number": float(r.answer_number), **_src("mgsm")})
    return rows


def write(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    tabs, bad = wmt_tables()
    ref, used = build_ref_text(tabs, bad)
    sets = {"ref_text": ref, "chat_prompts": build_chat(tabs, used), "mc": build_mc(), "mgsm": build_mgsm()}
    stats = {"seed": SEED, "sources": {k: dict(zip(("repo", "revision", "license"), v)) for k, v in SOURCES.items()},
             "files": {}}
    for name, rows in sets.items():
        p = out / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        by = Counter(r["lang"] for r in rows)
        extra = Counter(r.get("bench") or r.get("kind") or "" for r in rows)
        stats["files"][name] = {"rows": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                "per_lang": dict(by), "per_kind": dict(extra)}
    (out / "data_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "data")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--specbench-prompts", type=Path, default=None,
                    help="prompts.jsonl of the ML-SpecBench prompt set (default data/specbench_prompts.jsonl)")
    a = ap.parse_args()
    if a.specbench_prompts:
        globals()["SPECBENCH_PROMPTS"] = a.specbench_prompts
    if a.check:
        old = json.loads((a.out / "data_stats.json").read_text())
        with tempfile.TemporaryDirectory() as t:
            new = write(Path(t))
        bad = [k for k in old["files"] if old["files"][k]["sha256"] != new["files"][k]["sha256"]]
        print("identical" if not bad else f"DIFFERENT: {bad}")
        sys.exit(1 if bad else 0)
    s = write(a.out)
    for k, v in s["files"].items():
        print(f"{k:13s} {v['rows']:6d} rows  {v['per_kind']}  langs={len(v['per_lang'])}")


if __name__ == "__main__":
    main()
