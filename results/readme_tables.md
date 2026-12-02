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

<!-- BEGIN GENERATED: controls -->
| BF16 GGUF in llama.cpp vs BF16 in vLLM | KL English | KL non-English | largest absolute per-language KL | significant accuracy changes |
|---|---:|---:|---:|---:|
| `unsloth/Qwen3.8-27B-GGUF` BF16 @ `4af51b3` | −0.2 | −0.2 [−0.2, −0.1] | 0.7 | 1 of 77 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` BF16 @ `c099eb4` | +0.1 | −0.1 [−0.3, 0.2] | 1.9 | 3 of 77 |
<!-- END GENERATED: controls -->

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

<!-- BEGIN GENERATED: decomposition -->
| variant | KL English | KL non-English | non-English ratio to W4A4 | English ratio to W4A4 |
|---|---:|---:|---:|---:|
| gemma4-redhat-nvfp4-dq | 106.2 | 130.4 | 0.590 [0.582, 0.598] | 0.606 [0.577, 0.632] |
| gemma4-redhat-nvfp4-dqfused | 105.9 | 130.4 | 0.590 [0.582, 0.598] | 0.604 [0.575, 0.631] |
| gemma4-redhat-nvfp4@w4a16 | 105.3 | 130.5 | 0.590 [0.582, 0.598] | 0.601 [0.571, 0.628] |
| gemma4-redhat-nvfp4 | 175.3 | 221.2 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
<!-- END GENERATED: decomposition -->

<!-- BEGIN GENERATED: accuracy_intervals -->
- Accuracy cells have 139 to 400 items. The 95% interval of a cell's accuracy change against its reference (not of the accuracy level) is about 3 to 5 points wide: median full width 2.7 on Belebele to 4.8 on INCLUDE and MGSM. MGSM uses greedy chain of thought, which changes answers between engines running the same weights.
<!-- END GENERATED: accuracy_intervals -->
