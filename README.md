# ML-QuantBench

How much a quantized checkpoint diverges from its full-precision model, language by language. ML-QuantBench scores 13 quantized checkpoints of `Qwen/Qwen3.8-27B` and `google/gemma-4-26B-A4B-it` (FP8, NVFP4, AWQ INT4 and GGUF Q4_K), chosen by 30-day downloads, in 30 languages: by the KL divergence from the BF16 model on the BF16 model's own sampled answers, by the change in likelihood of human reference text, and by accuracy on Belebele, Global-MMLU-Lite, INCLUDE and MGSM. Follow-up runs repeat the measurements that depend on the KV-cache dtype with a BF16 KV cache, and split one NVFP4 checkpoint's divergence into weight and activation quantization.

## Results

<!-- BEGIN GENERATED: findings -->
- Across the 19 major non-English languages, the 4-bit checkpoints diverge 1.06x to 1.42x as much as in English (median language, translation prompts excluded); the official Qwen FP8 checkpoint 0.98x.
- On instruction prompts, which every language has, Zulu and Icelandic are both in the top three of 30 languages in 12 of 13 checkpoints, at 1.45x to 2.67x (Zulu) and 1.71x to 2.99x (Icelandic) the major-language median.
- Non-English penalty of the English-calibrated NVFP4 checkpoint relative to its counterpart calibrated on mixed or multilingual data (difference in differences, 1 = no difference): Gemma 0.90x [0.80, 1.01]; Qwen 0.98x [0.82, 1.17].
- The same contrasts with both sides on a BF16 KV cache: Gemma 0.88x [0.76, 1.02]; Qwen 1.05x [0.85, 1.29].
- The FP8 KV cache that vLLM selects by default for 3 checkpoints multiplies their non-English KL by 1.019 [1.002, 1.039] to 1.089 [1.068, 1.110] compared with the same checkpoint on a BF16 KV cache; the difference in differences includes 1 for all of them.
- The two NVFP4 checkpoints of Gemma 4 differ in non-English KL by 2.80x [2.73, 2.87] as served and 3.04x [2.96, 3.13] with both on a BF16 KV cache.
- `RedHatAI/gemma-4-26B-A4B-it-NVFP4`: with BF16 activations (Marlin) its non-English KL is 0.590x [0.582, 0.598] of the W4A4 value, with its weights dequantized offline 0.590x [0.582, 0.598]; vLLM's shared scale for fused projections changes KL by a factor of 1.000 [0.998, 1.002]. Its dequantized weights alone diverge 1.79x [1.75, 1.84] as much as `nvidia/Gemma-4-26B-A4B-NVFP4` in total (BF16 KV cache).
- The NVFP4 and AWQ checkpoints diverge 3.7x to 11.5x as much from BF16 outside English as the Unsloth UD-Q4_K_XL GGUF of the same model.
- Of 1,001 checkpoint, language and benchmark accuracy cells, 55 show a drop and 10 a gain whose 95% interval excludes zero; the BF16 weights run in llama.cpp instead of vLLM give 3 drops and 1 gain in 154 cells.
<!-- END GENERATED: findings -->

KL in millinats per token on the BF16 model's own samples; non-English is the mean over 29 languages with its 95% interval. The major-language gap is the median over the 19 major non-English languages of KL(language) / KL(English), translation prompts excluded. GGUF rows are measured in llama.cpp against the BF16 GGUF of the same repository, all other rows in vLLM against BF16. Accuracy cells are checkpoint, language and benchmark combinations (77 per checkpoint); a drop is significant when its 95% interval lies below zero.

<!-- BEGIN GENERATED: summary -->
| checkpoint @ revision | format | calibration (as documented) | BPW | KL English | KL non-English | major-language gap | mean Δ accuracy (pts) | significant drops | KL non-English, BF16 KV cache |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.8-27B-FP8` @ `c3a462c` | FP8 block | none | 8.66 | 3.8 | 4.0 [3.7, 4.4] | 0.98 | −0.11 | 2 of 77 | as measured |
| `unsloth/Qwen3.8-27B-NVFP4` @ `f0b7c9e` | NVFP4, FP8 KV | not documented | 6.40 | 17.9 | 26.2 [25.3, 27.1] | 1.28 | −0.71 | 7 of 77 | 25.5 [24.5, 26.4] |
| `cyankiwi/Qwen3.8-27B-AWQ-INT4` @ `e3a7009` | AWQ INT4 (W4A16) | not documented | 5.72 | 13.8 | 21.0 [20.2, 21.8] | 1.27 | −0.42 | 3 of 77 | as measured |
| `RadixArk/Qwen3.8-27B-NVFP4` @ `319f741` | NVFP4 MLP, FP8 attention, FP8 KV | English (cnn_dailymail) | 5.96 | 31.1 | 49.7 [48.2, 51.0] | 1.27 | −0.79 | 6 of 77 | 48.7 [47.3, 50.1] |
| `nvidia/Qwen3.8-27B-NVFP4` @ `482ca0f` | NVFP4 MLP, FP8 attention | about 14% multilingual | 5.96 | 25.9 | 42.0 [40.7, 43.3] | 1.30 | −0.60 | 3 of 77 | as measured |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_M @ `4af51b3` | GGUF UD-Q4_K_M | importance matrix | 4.85 | 6.0 | 8.2 [7.8, 8.7] | 1.09 | −0.06 | 2 of 77 | n/a |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL @ `4af51b3` | GGUF UD-Q4_K_XL | importance matrix | 5.17 | 3.6 | 5.7 [5.3, 6.2] | 1.28 | +0.04 | 0 of 77 | n/a |
| `nvidia/Gemma-4-26B-A4B-NVFP4` @ `a19cfe0` | NVFP4 experts only, FP8 KV | cnn_dailymail + Nemotron-v2 | 5.80 | 53.8 | 79.1 [76.0, 81.8] | 1.09 | −0.56 | 6 of 77 | 72.7 [69.7, 75.3] |
| `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` @ `5c5db8a` | AWQ INT4 (W4A16) | not documented | 5.30 | 59.1 | 82.7 [79.7, 85.4] | 1.20 | −0.46 | 4 of 77 | as measured |
| `RedHatAI/gemma-4-26B-A4B-it-NVFP4` @ `5557756` | NVFP4 all linear layers | English (UltraChat) | 5.04 | 175.3 | 221.2 [214.9, 226.2] | 1.06 | −1.92 | 18 of 77 | as measured |
| `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` @ `ed35d7a` | FP8 dynamic | none | 8.42 | 13.5 | 20.1 [19.1, 20.9] | 1.18 | −0.24 | 2 of 77 | as measured |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_M @ `c099eb4` | GGUF UD-Q4_K_M | importance matrix | 5.37 | 10.3 | 19.7 [18.7, 20.6] | 1.42 | −0.14 | 1 of 77 | n/a |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL @ `c099eb4` | GGUF UD-Q4_K_XL | importance matrix | 5.39 | 10.5 | 19.3 [18.3, 20.2] | 1.40 | −0.06 | 1 of 77 | n/a |
<!-- END GENERATED: summary -->

**Engine control.** The BF16 GGUF run in llama.cpp, scored against BF16 in vLLM on the same samples. It bounds how much of a GGUF row can be engine difference rather than quantization.

<!-- BEGIN GENERATED: controls -->
| BF16 GGUF in llama.cpp vs BF16 in vLLM | KL English | KL non-English | largest absolute per-language KL | significant accuracy changes |
|---|---:|---:|---:|---:|
| `unsloth/Qwen3.8-27B-GGUF` BF16 @ `4af51b3` | −0.2 | −0.2 [−0.2, −0.1] | 0.7 | 1 of 77 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` BF16 @ `c099eb4` | +0.1 | −0.1 [−0.3, 0.2] | 1.9 | 3 of 77 |
<!-- END GENERATED: controls -->

**Calibration contrasts.** Difference in differences: the ratio of two checkpoints' non-English penalties (geometric mean over 29 languages of KL(language) / KL(English)). Above 1, checkpoint A penalises non-English relatively more than B. Paired: both checkpoints are scored on the same samples and resampled together.

<!-- BEGIN GENERATED: contrasts -->
| A | B | comparison | KL ratio English | KL ratio non-English | difference in differences |
|---|---|---|---:|---:|---:|
| qwen38-radixark-nvfp4 | qwen38-nvidia-nvfp4 | English vs ~14% multilingual calibration (pre-registered) | 1.20 [1.02, 1.45] | 1.18 [1.15, 1.21] | 0.98 [0.82, 1.17] |
| qwen38-radixark-nvfp4@kvbf16 | qwen38-nvidia-nvfp4 | same, both with a BF16 KV cache | 1.11 [0.90, 1.38] | 1.16 [1.13, 1.19] | 1.05 [0.85, 1.29] |
| qwen38-unsloth-nvfp4 | qwen38-nvidia-nvfp4 | undocumented vs multilingual calibration | 0.69 [0.58, 0.82] | 0.62 [0.60, 0.64] | 0.92 [0.77, 1.09] |
| qwen38-unsloth-nvfp4@kvbf16 | qwen38-nvidia-nvfp4 | same, both with a BF16 KV cache | 0.75 [0.60, 0.92] | 0.61 [0.58, 0.63] | 0.83 [0.67, 1.04] |
| qwen38-fp8 | qwen38-nvidia-nvfp4 | data-free vs multilingual | 0.14 [0.11, 0.19] | 0.10 [0.09, 0.10] | 0.66 [0.47, 0.88] |
| qwen38-radixark-nvfp4 | qwen38-radixark-nvfp4@kvbf16 | KV cache effect: FP8 (scale 1.0) vs BF16 | 1.09 [0.96, 1.25] | 1.02 [1.00, 1.04] | 0.93 [0.81, 1.06] |
| qwen38-unsloth-nvfp4 | qwen38-unsloth-nvfp4@kvbf16 | KV cache effect: FP8 (calibrated) vs BF16 | 0.93 [0.77, 1.11] | 1.03 [1.00, 1.05] | 1.11 [0.92, 1.34] |
| gemma4-redhat-nvfp4 | gemma4-nvidia-nvfp4 | English-only vs mostly-English calibration (pre-registered) | 3.26 [2.90, 3.65] | 2.80 [2.73, 2.87] | 0.90 [0.80, 1.01] |
| gemma4-redhat-nvfp4 | gemma4-nvidia-nvfp4@kvbf16 | same, nvidia with a BF16 KV cache like RedHat | 3.64 [3.16, 4.20] | 3.04 [2.96, 3.13] | 0.88 [0.76, 1.02] |
| gemma4-redhat-fp8 | gemma4-nvidia-nvfp4 | data-free vs mostly English | 0.25 [0.21, 0.29] | 0.25 [0.24, 0.27] | 1.04 [0.88, 1.27] |
| gemma4-unsloth-udq4km | gemma4-nvidia-nvfp4 | imatrix GGUF vs NVFP4 (cross-engine, same samples) | 0.19 [0.14, 0.25] | 0.25 [0.24, 0.26] | 1.30 [1.01, 1.76] |
| gemma4-nvidia-nvfp4 | gemma4-nvidia-nvfp4@kvbf16 | KV cache effect: FP8 (scale 1.0) vs BF16 | 1.12 [1.02, 1.22] | 1.09 [1.07, 1.11] | 0.99 [0.90, 1.08] |
| gemma4-redhat-nvfp4 | gemma4-redhat-nvfp4@w4a16 | activation quantization: W4A4 vs W4A16, same weights | 1.66 [1.59, 1.75] | 1.70 [1.67, 1.72] | 1.01 [0.96, 1.06] |
| gemma4-redhat-nvfp4@w4a16 | gemma4-redhat-nvfp4-dqfused | Marlin W4A16 vs offline-dequantized BF16 with the same fused scales (should be ~1) | 0.99 [0.98, 1.01] | 1.00 [1.00, 1.00] | 1.01 [1.00, 1.02] |
| gemma4-redhat-nvfp4-dqfused | gemma4-redhat-nvfp4-dq | vLLM fused-scale rule vs per-projection scales | 1.00 [0.99, 1.01] | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.01] |
| gemma4-redhat-nvfp4-dq | gemma4-nvidia-nvfp4@kvbf16 | RedHat weight error alone vs nvidia (BF16 KV) | 2.21 [1.92, 2.57] | 1.79 [1.75, 1.84] | 0.86 [0.74, 1.00] |

Calibration-language subset test, qwen38-radixark-nvfp4 vs qwen38-nvidia-nvfp4: the KL ratio in German, Spanish, French, Japanese and Chinese (the non-English languages of nvidia's calibration data) over the other 24 non-English languages is 0.96 [0.91, 1.03].

Calibration-language subset test, qwen38-radixark-nvfp4@kvbf16 vs qwen38-nvidia-nvfp4: the KL ratio in German, Spanish, French, Japanese and Chinese (the non-English languages of nvidia's calibration data) over the other 24 non-English languages is 1.00 [0.93, 1.06].
<!-- END GENERATED: contrasts -->

**Zulu and Icelandic.** The ten added languages receive instruction and translation prompts only, so the tail is measured on instruction prompts, which every language has. Ratios to the median major language; ranks among 30 languages; the last two columns divide each language's KL by the BF16 model's entropy on its own samples in that language.

<!-- BEGIN GENERATED: tail -->
| checkpoint | Zulu / major median | Icelandic / major median | Zulu rank | Icelandic rank | Zulu per nat of entropy | Icelandic per nat of entropy |
|---|---:|---:|---:|---:|---:|---:|
| `cyankiwi/Qwen3.8-27B-AWQ-INT4` @ `e3a7009` | 2.08 | 1.83 | 1 | 3 | 1.10 | 0.93 |
| `Qwen/Qwen3.8-27B-FP8` @ `c3a462c` | 1.85 | 2.35 | 4 | 2 | 0.91 | 1.12 |
| `nvidia/Qwen3.8-27B-NVFP4` @ `482ca0f` | 1.94 | 1.94 | 2 | 1 | 1.01 | 0.97 |
| `RadixArk/Qwen3.8-27B-NVFP4` @ `319f741` | 2.12 | 1.88 | 1 | 2 | 1.14 | 0.97 |
| `unsloth/Qwen3.8-27B-NVFP4` @ `f0b7c9e` | 1.45 | 1.71 | 3 | 1 | 0.84 | 0.95 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_M @ `4af51b3` | 1.83 | 2.46 | 3 | 1 | 0.89 | 1.15 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL @ `4af51b3` | 1.80 | 2.11 | 2 | 1 | 0.98 | 1.11 |
| `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` @ `5c5db8a` | 1.94 | 2.26 | 2 | 1 | 1.20 | 1.74 |
| `nvidia/Gemma-4-26B-A4B-NVFP4` @ `a19cfe0` | 2.67 | 2.99 | 2 | 1 | 1.56 | 2.18 |
| `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` @ `ed35d7a` | 2.13 | 2.85 | 2 | 1 | 1.25 | 2.09 |
| `RedHatAI/gemma-4-26B-A4B-it-NVFP4` @ `5557756` | 2.03 | 2.37 | 2 | 1 | 1.13 | 1.66 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_M @ `c099eb4` | 1.97 | 2.71 | 2 | 1 | 1.16 | 1.99 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL @ `c099eb4` | 1.99 | 2.72 | 2 | 1 | 1.17 | 1.99 |
<!-- END GENERATED: tail -->

**Human reference text.** Extra negative log-likelihood, relative to BF16, on 60 WMT24++ documents per language, and the change in top-1 next-token agreement. Qwen3.8 is scored on the raw documents. `google/gemma-4-26B-A4B-it` assigns the raw documents 6.9 nats per token in BF16, and 10.4 with its BOS token, so its documents are scored as the model's reply inside its chat template (pre-registered format `reply_empty`, BF16 3.7 nats per token). For Gemma 4 only the top-1 change is shown: on text the BF16 model fits this poorly, a flatter distribution lowers the NLL, so the sign of ΔNLL does not track divergence (Controls, V18; the full values are in `results/tables/per_language.csv`). The two models' reference-text columns use different formats and are not comparable.

<!-- BEGIN GENERATED: reference_text -->
| checkpoint | vs | ΔNLL English (%) | ΔNLL non-English, mean (%) | Δ top-1 non-English, mean (pts) |
|---|---|---:|---:|---:|
| `Qwen/Qwen3.8-27B-FP8` @ `c3a462c` | qwen38-bf16 | +0.07 | +0.10 | −0.05 |
| `unsloth/Qwen3.8-27B-NVFP4` @ `f0b7c9e` | qwen38-bf16 | +0.45 | +0.65 | −0.24 |
| `cyankiwi/Qwen3.8-27B-AWQ-INT4` @ `e3a7009` | qwen38-bf16 | +0.29 | +0.56 | −0.20 |
| `RadixArk/Qwen3.8-27B-NVFP4` @ `319f741` | qwen38-bf16 | +1.33 | +1.74 | −0.72 |
| `nvidia/Qwen3.8-27B-NVFP4` @ `482ca0f` | qwen38-bf16 | +1.03 | +1.35 | −0.59 |
| `unsloth/Qwen3.8-27B-GGUF` BF16 @ `4af51b3` | qwen38-bf16 | +0.00 | −0.02 | +0.02 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_M @ `4af51b3` | qwen38-gguf-bf16 | +0.06 | +0.18 | −0.05 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL @ `4af51b3` | qwen38-gguf-bf16 | +0.02 | +0.14 | −0.02 |

Gemma 4, documents as the model's reply inside its chat template (format `reply_empty`, scored from the first document token):

| checkpoint | vs | Δ top-1 English (pts) | Δ top-1 non-English, mean (pts) |
|---|---|---:|---:|
| `nvidia/Gemma-4-26B-A4B-NVFP4` @ `a19cfe0` | gemma4-bf16 | −0.02 | −0.34 |
| `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` @ `5c5db8a` | gemma4-bf16 | −0.32 | −0.41 |
| `RedHatAI/gemma-4-26B-A4B-it-NVFP4` @ `5557756` | gemma4-bf16 | −0.68 | −1.00 |
| `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` @ `ed35d7a` | gemma4-bf16 | −0.08 | −0.04 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` BF16 @ `c099eb4` | gemma4-bf16 | +0.00 | −0.03 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_M @ `c099eb4` | gemma4-gguf-bf16 | −0.17 | −0.03 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL @ `c099eb4` | gemma4-gguf-bf16 | −0.20 | −0.03 |
| gemma4-redhat-nvfp4-dq (derived from `RedHatAI/gemma-4-26B-A4B-it-NVFP4`) | gemma4-bf16 | −0.08 | −0.50 |
| gemma4-redhat-nvfp4-dqfused (derived from `RedHatAI/gemma-4-26B-A4B-it-NVFP4`) | gemma4-bf16 | −0.16 | −0.46 |

Not shown: 4 variants scored on their own samples only (KV-cache and decomposition controls) or without a valid reference-text format on both sides.
<!-- END GENERATED: reference_text -->

**RedHat NVFP4 decomposition.** `RedHatAI/gemma-4-26B-A4B-it-NVFP4` run as published (W4A4), through Marlin with BF16 activations (`@w4a16`), and with its weights dequantized offline to BF16 using each projection's own scale (`-dq`) or vLLM 0.34.0's shared scale for fused projections (`-dqfused`). All on the same BF16 samples and a BF16 KV cache; KL is not additive, so the ratios compare levels.

<!-- BEGIN GENERATED: decomposition -->
| variant | KL English | KL non-English | non-English ratio to W4A4 | English ratio to W4A4 |
|---|---:|---:|---:|---:|
| gemma4-redhat-nvfp4-dq | 106.2 | 130.4 | 0.590 [0.582, 0.598] | 0.606 [0.577, 0.632] |
| gemma4-redhat-nvfp4-dqfused | 105.9 | 130.4 | 0.590 [0.582, 0.598] | 0.604 [0.575, 0.631] |
| gemma4-redhat-nvfp4@w4a16 | 105.3 | 130.5 | 0.590 [0.582, 0.598] | 0.601 [0.571, 0.628] |
| gemma4-redhat-nvfp4 | 175.3 | 221.2 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
<!-- END GENERATED: decomposition -->

Per-language values for every checkpoint and metric are in [`results/tables/`](results/tables/): `checkpoints.csv`, `per_language.csv`, `contrasts.csv`, `tail.csv`, `decomposition.csv`. Per-item scores are published as the [`Cis-Labs/ML-QuantBench`](https://huggingface.co/datasets/Cis-Labs/ML-QuantBench) dataset.

## Method

**Checkpoints.** The most downloaded quantized derivatives of each base model on Hugging Face (30-day downloads on 2026-11-30) that run on a CUDA GPU, at pinned revisions (`variants.py`, full 40-character revisions; licences in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). MLX builds and fine-tuned or abliterated derivatives are excluded.

| base model | revision | quantized checkpoints |
|---|---|---|
| `Qwen/Qwen3.8-27B` (dense) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | `Qwen/Qwen3.8-27B-FP8`, `unsloth/Qwen3.8-27B-NVFP4`, `cyankiwi/Qwen3.8-27B-AWQ-INT4`, `RadixArk/Qwen3.8-27B-NVFP4`, `nvidia/Qwen3.8-27B-NVFP4`, `unsloth/Qwen3.8-27B-GGUF` (UD-Q4_K_M, UD-Q4_K_XL) |
| `google/gemma-4-26B-A4B-it` (MoE, 4B active) | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | `nvidia/Gemma-4-26B-A4B-NVFP4`, `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`, `RedHatAI/gemma-4-26B-A4B-it-NVFP4`, `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`, `unsloth/gemma-4-26B-A4B-it-GGUF` (UD-Q4_K_M, UD-Q4_K_XL) |

**Languages.** 30: the 20 ML-SpecBench languages (English, Chinese, Spanish, French, German, Japanese, Arabic, Portuguese, Russian, Korean, Hindi, Turkish, Vietnamese, Polish, Indonesian, Ukrainian, Danish, Thai, Bengali, Swahili) and Tamil, Telugu, Marathi, Urdu, Persian, Hebrew, Greek, Zulu, Filipino and Icelandic.

**Inputs** (`build_data.py`, deterministic, pinned dataset revisions, sha256 per file in `data/data_stats.json`):

| set | per language | source |
|---|---|---|
| chat prompts | 25. The 20 ML-SpecBench languages: the ML-SpecBench prompts (10 m-ArenaHard chat, 5 Aya Dolly instructions, 5 Global-MMLU reasoning, 5 WMT24++ translation). The 10 added languages: 15 Aya Dolly instructions (NLLB translations; English prompt with a reply-in-Filipino instruction for Filipino) and 10 WMT24++ translation prompts | `CohereLabs/m-ArenaHard`, `CohereLabs/aya_evaluation_suite`, `CohereLabs/Global-MMLU`, `google/wmt24pp` |
| reference text | 60 WMT24++ documents, the same documents in every language (human post-edited references; English is the source side) | `google/wmt24pp` |
| multiple choice | Belebele 300 (30 languages), Global-MMLU-Lite 400 (13), INCLUDE up to 250 (23) | `facebook/belebele`, `CohereLabs/Global-MMLU-Lite`, `CohereLabs/include-base-44` |
| math | MGSM, 250 problems (11 languages) | `juletxara/mgsm` |

**Metrics.**
- *KL on own samples.* The BF16 model samples two answers per chat prompt (temperature 1, top-p 1, no top-k, at most 384 tokens, thinking off, fixed seeds): 1,500 per base model. Every checkpoint scores the same token sequences teacher-forced. KL(BF16 ‖ quant) per token is the mean over answer tokens of log p_BF16 − log p_quant, an unbiased Monte-Carlo estimate; per language it is the ratio of sums over that language's 50 samples. All checkpoints of a base model receive identical token ids (`prepare.py`).
- *Reference text.* Extra negative log-likelihood and top-1 agreement change on the reference documents, teacher-forced.
- *Accuracy.* Multiple choice: the first answer token's log-probabilities for A/B/C/D (greedy, one token). MGSM: greedy step-by-step answer, at most 768 tokens, last number after "Answer:". Accuracy change and the share of changed answers, paired over items.
- *Pooled statistics.* Non-English KL is the equal-weight mean over 29 languages; the geometric-mean gap is the geometric mean over 29 languages of KL(language) / KL(English); the major-language gap is described under Results.
- *Bits per weight.* The GGUF file's bits per weight as llama.cpp reports it; for vLLM, the loaded weight memory divided by the text model's parameter count (`results/bpw.json`, parsed from the run log by `tables.py --log`).
- *Intervals.* 95% percentile bootstrap, 2,000 resamples. KL and gaps resample prompts (both samples of a prompt together), stratified by language, with identical resamples for every checkpoint scored on the same samples (seed 20261201); accuracy resamples items.

**Serving.** One NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, sm_120), where NVFP4 runs as 4-bit weights and activations on FP4 tensor cores. vLLM 0.34.0 (torch 2.14.0+cu130, compressed-tensors 0.17.0), offline `LLM` API, `max_model_len` 8192, `max_num_seqs` 256, `max_num_batched_tokens` 8192, GPU memory utilization 0.88, prefix caching off, text only, KV-cache dtype as the checkpoint declares it. GGUF in llama.cpp b12864 (commit `2924a0e`): a libllama scorer (`gguf/score.cpp`) for teacher-forced scoring, `llama-server` with 32 slots for generation. Python 3.12, CUDA 13.0. One process per checkpoint.

## Controls

The code refers to these by label.

| label | issue | handling |
|---|---|---|
| V1 | `google/gemma-4-26B-A4B-it` declares a BOS token but no `add_bos_token`; its chat template starts every sequence with BOS. Run 1 scored the reference documents without it (BF16 NLL 6.91 nats per token). | Rescored with BOS (`score_refbos.parquet`): BF16 NLL 10.43 in vLLM and 10.40 in llama.cpp, flat over document position. Neither raw format passes the validity rule (`refchat.RULE`: NLL at most 4.5 nats per token, context helps, no rising position bucket), so neither is reported. A pre-registered sequence of chat-wrapped formats followed (`refchat.py`, `diag_gemma_ref.py`); the first to pass on all 1,800 documents is used (`score_refchat.parquet`). Qwen3.8 has no BOS token and its raw documents pass the rule (2.31). |
| V2 | The ten added languages have a different prompt mix from the 20 ML-SpecBench languages. | Claims about the added languages use instruction prompts only. |
| V5 | With `kv_cache_dtype="auto"`, vLLM 0.34.0 gives `RadixArk/Qwen3.8-27B-NVFP4`, `unsloth/Qwen3.8-27B-NVFP4` and `nvidia/Gemma-4-26B-A4B-NVFP4` the FP8 KV cache their configs declare (scale 1.0 for the two ModelOpt checkpoints). | The summary table reports them as served by default. The follow-up rescores the three with `kv_cache_dtype="bfloat16"` (`@kvbf16`, last column) and repeats the calibration contrasts at equal KV cache. Reference text of `nvidia/Gemma-4-26B-A4B-NVFP4` is scored as served. |
| V6 | vLLM 0.34.0 applies one global scale to fused NVFP4 projections and warns that the RedHat and nvidia Gemma checkpoints carry different scales per partition. | Decomposition of the RedHat checkpoint (`@w4a16`, `-dq`, `-dqfused`; `dequant_redhat.py`). In RedHat's checkpoint 5 of 30 fused q/k/v groups have mismatched scales, all on `q_proj`, which Gemma 4 normalises per head right after the projection; no gate/up or input scale differs. The nvidia checkpoint's gate/up warning was not tested. |
| V7 | Engine noise floor. | The BF16 GGUF in llama.cpp is scored against vLLM BF16 on the same samples (engine control rows). |
| V9 | Two samples per prompt are not independent. | Intervals resample prompts. |
| V10 | GlotLID labels close relatives of some languages (Hindi as Angika, German as Swiss German, Danish as Bokmål, Zulu as Swati or Ndebele, Swahili as Congo Swahili). | Verified siblings accepted (`lid.SIBLINGS`). Reply-language fidelity is computed but not reported: no checkpoint differs from its BF16 reference beyond the interval. |
| V13 | llama-server b12864 reports `stop_type`, not `stopped_eos`. | `qb_gguf.finish_reason` reads both; unused by any metric. |
| V17 | The chat-wrapped format for Gemma 4 was chosen on 60 documents (2 per language) before scoring all 1,800. The first pre-registered format, `reply` (a one-line user request), scored 4.78 nats per token there and failed the rule; `reply_empty` (empty user turn) scored 4.49 and passed. | `reply_empty` passed on all 1,800 documents (3.735 in vLLM, 3.737 in llama.cpp). `reply` was not scored on the full set. |
| V18 | On the wrapped documents Gemma 4 BF16 gives probability below 0.001 to 22% of tokens (Qwen3.8 on raw text: 7%). A checkpoint with a flatter distribution gains on those tokens and loses on the rest; for `RedHatAI/gemma-4-26B-A4B-it-NVFP4` the net ΔNLL is negative (−2.7%) while it loses the most top-1 agreement. | Gemma 4 reference text is reported as the top-1 change only, which orders the six published checkpoints almost as KL does (Spearman −0.94; ΔNLL: +0.14). ΔNLL stays in the per-language tables. `checks_followup.py` (section R) recomputes the token-level pattern. |
| V19 | Accuracy intervals are percentiles of a discrete statistic; two cells have an upper bound of exactly 0, so per-checkpoint drop counts can move by one between bootstrap streams. | Counts in this README come from `tables.py` (analyze.py default streams), which `checks.py` asserts. |

## Reproduce

On a machine with one GPU of at least 96 GB (NVFP4 W4A4 needs Blackwell; the BF16 references need the memory), Ubuntu 24.04 and CUDA 13.0:

```bash
git clone https://github.com/Cis-Labs-Hub/ml-quantbench && cd ml-quantbench
bash setup_vm.sh                       # build tools, uv, .venv with vllm==0.34.0 (Python 3.12), RECORD check
source .venv/bin/activate
bash gguf/build.sh                     # llama.cpp b12864 + gguf/score into ./llama.cpp (ARCH=120a-real by default)

# inputs: the ML-SpecBench prompt set, then the four evaluation sets (sha256 checked against data/data_stats.json)
hf download Cis-Labs/ML-SpecBench prompts.jsonl --repo-type dataset --revision 7eafddf332d493d3b3b8c8982bba6ee701c1e6a0 --local-dir data
mv data/prompts.jsonl data/specbench_prompts.jsonl
python build_data.py --out data
python build_data.py --out data --check          # prints "identical"

# run 1: all 17 checkpoints (13 quantized, 2 BF16 references, 2 BF16 GGUF engine controls) -> results_raw/
BASES="qwen38 gemma4" bash run_audit.sh > qb.log 2>&1
# follow-up controls (V1, V5, V6) into the same results_raw/; run-1 files are never overwritten. Stages: kv (BF16 KV
# cache), bos (reference text with BOS), refchat (chat-wrapped reference text, pre-registered format choice), v6
# (RedHat decomposition), report
bash run_followup.sh >> qb_followup.log 2>&1
```

`SMOKE=1 VARIANTS="qwen38-bf16 qwen38-nvidia-nvfp4" bash run_audit.sh` runs 4 items per language and file. Both chains resume where they stopped when relaunched. A single checkpoint: `python qb_vllm.py --model nvidia/Qwen3.8-27B-NVFP4 --revision 482ca0f3832238542f8f5295dde86b5f22711d80 --tokenizer Qwen/Qwen3.8-27B --tokenizer-revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --name qwen38-nvidia-nvfp4 --work work/qwen38 --out results_raw/qwen38-nvidia-nvfp4`.

Tables, figures and checks, on any CPU machine (numpy, pandas, pyarrow; matplotlib for figures). Except `tables.py --check` and the synthetic `test_cpu.py`, they read the raw results of the GPU run above (`results_raw/` and `qb.log`), which are not part of this repository:

```bash
python tables.py --results results_raw --log qb.log --readme README.md --hf hf_dataset   # results/, README blocks, dataset files
python tables.py --check                                   # README blocks equal results/readme_tables.md
python checks.py results_raw --log qb.log                  # recomputes and asserts run 1's pooled statistics
python checks_followup.py results_raw                      # the same for the follow-up variants and reference text
python figures.py --results results_raw --followup results_raw --out figures
python analyze.py --results results_raw --pooled --base gemma4 --out report_gemma4      # pooled.md / pooled.json
python test_cpu.py                                         # synthetic tests; QB_RESULTS=results_raw adds integration
```

## Limitations

- Two base models, one GPU type, one vLLM version and one llama.cpp build. NVFP4 results are for Blackwell FP4 tensor cores; other GPUs run NVFP4 checkpoints through other kernels.
- The checkpoints are public builds that differ in tool, quantized layers, scale algorithm and KV-cache dtype at once. The calibration contrasts compare checkpoints people download; they are not a controlled test of calibration language. The KV-cache dtype is controlled in a follow-up; layer scope and scale algorithm are not separated.
- Reference-text metrics for Gemma 4 depend on how plain text is presented to an instruction-tuned model (Controls, V1, V17, V18); KL on the model's own samples does not.
- 25 prompts and 50 samples per language. English KL carries intervals of roughly ±15 to 20%, so single-language ratios to English are noisy; the tables report pooled ratios and paired contrasts.
- KL is measured on 384-token answers sampled at temperature 1 with thinking off, not on long or thinking-mode generations.
- KL scales with the BF16 model's own uncertainty in a language; on Qwen3.8 the per-language ranking largely follows it.
- Most non-English prompts are machine-translated (m-ArenaHard, Aya Dolly). The Filipino instruction prompts are English with a reply-in-Filipino instruction.
- GGUF rows are relative to the BF16 GGUF in llama.cpp, vLLM rows to vLLM BF16. The engine control above bounds the difference.
<!-- BEGIN GENERATED: accuracy_intervals -->
- Accuracy cells have 139 to 400 items. The 95% interval of a cell's accuracy change against its reference (not of the accuracy level) is about 3 to 5 points wide: median full width 2.7 on Belebele to 4.8 on INCLUDE and MGSM. MGSM uses greedy chain of thought, which changes answers between engines running the same weights.
<!-- END GENERATED: accuracy_intervals -->

## Citation

```bibtex
@misc{cislabs2026mlquantbench,
  title  = {{ML-QuantBench}: Quantized Checkpoints Across 30 Languages},
  author = {{Cis Labs}},
  year   = {2026},
  url    = {https://github.com/Cis-Labs-Hub/ml-quantbench}
}
```

Third-party models, datasets and software, with licences and pinned revisions, are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

Cis Labs is an AI research lab. Towards intelligence for everyone.
[cislabsai.com](https://cislabsai.com) · [Hugging Face](https://huggingface.co/Cis-Labs) · [GitHub](https://github.com/Cis-Labs-Hub)
