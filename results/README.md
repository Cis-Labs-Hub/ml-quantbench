# Results

Every file here is written by `tables.py` from a results directory of per-variant parquets (`run_audit.sh`, extended by
`run_followup.sh`). Regenerate with `python tables.py --results results_raw --log qb.log --readme README.md`.

| file | contents |
|---|---|
| `tables/checkpoints.csv` | one row per variant: repository, revision, format, reference, bits per weight, KL in English and non-English with 95% intervals, geometric-mean and major-language gaps, accuracy summary, reference-text summary |
| `tables/per_language.csv` | one row per variant and language: KL, gap to English, reference-text ΔNLL and Δtop-1 (raw or chat-wrapped documents), accuracy change, accuracy and answer-flip rate per benchmark, with 95% intervals |
| `tables/contrasts.csv` | paired difference-in-differences contrasts and the calibration-language subset test |
| `tables/tail.csv` | Zulu and Icelandic on instruction prompts: ratio to the major-language median, rank, per nat of BF16 entropy |
| `tables/decomposition.csv` | RedHat NVFP4 decomposition (written when the follow-up variants are present) |
| `bpw.json` | bits per weight per checkpoint, parsed from the run log |
| `readme_tables.md` | the generated blocks of the main README (`tables.py --check` compares them) |

KL is in millinats per token; empty cells are metrics that do not apply to a variant or are not valid for it (Gemma 4
reference text in its raw and BOS-prefixed formats; Qwen3.8 has no chat-wrapped reference text). Per-item scores are in the `Cis-Labs/ML-QuantBench` dataset.
