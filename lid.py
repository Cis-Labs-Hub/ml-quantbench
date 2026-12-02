"""Language-ID fidelity for ML-QuantBench: is each greedy chat reply written in the prompt's language?
Runs after the audit (CPU): GlotLID v3 (cis-lmu/glotlid model_v3.bin @e9592e0, Apache-2.0 plus notices)
via fasttext.

  python lid.py --results results                 # writes results/<variant>/fidelity_lid.parquet for every variant

A reply counts as in-language when GlotLID's top label for its first 1,500 characters of prose (code removed) has an
accepted ISO 639-3 code for the prompt language (macro-language variants accepted, e.g. cmn/zho, arb/ara, pes/fas,
swh/swa, tgl/fil) or, for languages with a distinctive script, any label in that script. Replies whose label is
und/zxx or whose top probability is below 0.5 (mostly code) are undetermined and left out of the rate. Code-heavy replies are misjudged for every checkpoint alike, so the comparison with BF16 holds.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from langs import INFO  # noqa: E402

EXTRA = {"zh": {"cmn", "zho", "yue"}, "ar": {"arb", "ara", "ars", "acm", "apc", "ary", "arz"}, "fa": {"pes", "fas", "prs"},
         "sw": {"swh", "swa"}, "fil": {"tgl", "fil"}, "id": {"ind", "zsm", "msa"}, "ur": {"urd"}, "hi": {"hin"},
         "mr": {"mar"}, "pt": {"por"}, "da": {"dan"}, "uk": {"ukr"}, "el": {"ell"}, "is": {"isl"}, "zu": {"zul"}}
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
# languages with a distinctive script: any GlotLID label in that script counts (e.g. Chinese is often labelled wuu/yue)
SCRIPTS = {"zh": {"Hani", "Hans", "Hant"}, "ja": {"Jpan", "Hira", "Kana"}, "ko": {"Hang", "Kore"}, "th": {"Thai"},
           "el": {"Grek"}, "he": {"Hebr"}, "bn": {"Beng"}, "ta": {"Taml"}, "te": {"Telu"}}
MIN_PROB = 0.5  # below this (or "und"/"zxx": no linguistic content, e.g. code) a reply counts as undetermined
# Close relatives GlotLID confuses with the prompt language (README.md, Controls: V10). Each was checked on the stored
# fidelity_lid.parquet + fidelity.parquet of run 1: the replies are in the prompt language.
#   hi anp_Deva 172 replies (standard Hindi: "है", "के लिए"), de gsw_Latn 41 (standard German), da nob_Latn 23
#   (Danish: "Himalayaerne ligger i Asien"), zu ssw_Latn 22 and nde_Latn 8 (Zulu: "Ngokusekelwe ku-..."),
#   sw swc_Latn 21 (standard Swahili).
# Deliberately NOT accepted: zu xho_Latn (15). Those replies are Xhosa ("umzekelo", "okanye", "kuxhomekeke"), all from
# Qwen3.8 (BF16 included), so they are a real language switch, not a LID error. Also not accepted: replies labelled
# eng_Latn (genuine English), and one-off labels (th tir_Ethi, mr anp_Deva, fil bcl/pag/cbk) that were not checked.
SIBLINGS = {"hi": {"anp_Deva"}, "de": {"gsw_Latn"}, "da": {"nob_Latn"}, "zu": {"ssw_Latn", "nde_Latn"},
            "sw": {"swc_Latn"}}


def accepted(lang):
    return {INFO[lang]["belebele"].split("_")[0]} | EXTRA.get(lang, set())


def in_language(label, lang, siblings=True):
    """siblings=False reproduces run 1's rule (the lid_ok column of its fidelity_lid.parquet files)."""
    code, _, script = label.partition("_")
    if lang == "zh" and code in ("jpn", "kor"):
        return False
    if siblings and label in SIBLINGS.get(lang, ()):
        return True
    return code in accepted(lang) or script in SCRIPTS.get(lang, set())


def determinable(label, prob):
    return label.split("_")[0] not in ("und", "zxx") and prob >= MIN_PROB


def load_model():
    import fasttext
    from huggingface_hub import hf_hub_download
    return fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model_v3.bin",
                                               revision="e9592e0a9bc3b6f2a946de94faaa188d1dd6f522"))


def predict(model, text):
    t = re.sub(r"\s+", " ", CODE.sub(" ", text)).strip()[:1500]
    if len(t) < 10:
        return "und", 0.0
    res = model.f.predict(t, 1, 0.0, "strict")  # low-level call: fasttext's wrapper breaks under numpy 2
    if not res:
        return "und", 0.0
    prob, label = res[0]
    return label.replace("__label__", ""), float(prob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    model = load_model()
    for f in sorted(a.results.glob("*/fidelity.parquet")):
        out = f.with_name("fidelity_lid.parquet")
        if out.exists():
            continue
        df = pd.read_parquet(f)
        pred = [predict(model, t) for t in df.text]
        df["lid"] = [p[0] for p in pred]
        df["lid_prob"] = [p[1] for p in pred]
        df["lid_det"] = [determinable(*p) for p in pred]
        df["lid_ok"] = [in_language(p[0], l) for p, l in zip(pred, df.lang)]
        df.drop(columns=["text"]).to_parquet(out, index=False)
        det = df[df.lid_det]
        print(f"[lid] {f.parent.name}: {100 * det.lid_ok.mean():.1f}% in-language ({len(det)}/{len(df)} determinable)",
              flush=True)


if __name__ == "__main__":
    main()
