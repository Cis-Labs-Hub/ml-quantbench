# Third-party notices

The code in this repository is released under Apache-2.0 (see `LICENSE`). It downloads, but does not redistribute,
the models, datasets and software below. Revisions are the ones used for the published results. Licences are as stated
on each model or dataset card at the pinned revision, or in the software repository's licence file.

## Models

| model | revision | licence | role |
|---|---|---|---|
| [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | Apache-2.0 | BF16 reference; tokenizer for every Qwen3.8 checkpoint |
| [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | Apache-2.0 | quantized checkpoint |
| [`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) | `f0b7c9e722f5565102fff8481c99e4d86ae099c7` | Apache-2.0 | quantized checkpoint |
| [`cyankiwi/Qwen3.8-27B-AWQ-INT4`](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4) | `e3a700906e6a73ba4290b1873dc2ba8198527ab5` | Apache-2.0 | quantized checkpoint |
| [`RadixArk/Qwen3.8-27B-NVFP4`](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4) | `319f741cce68d7914884900c138a1fbb70a42f30` | Apache-2.0 | quantized checkpoint |
| [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | `482ca0f3832238542f8f5295dde86b5f22711d80` | Apache-2.0 | quantized checkpoint |
| [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | `4af51b3542f775b0a8e4b310bfb3f17e01c306c9` | Apache-2.0 | BF16 GGUF (engine control and GGUF reference), UD-Q4_K_M, UD-Q4_K_XL |
| [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | Apache-2.0 ([Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license)) | BF16 reference; tokenizer for every Gemma 4 checkpoint; reference weights for `dequant_redhat.py` |
| [`nvidia/Gemma-4-26B-A4B-NVFP4`](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4) | `a19cfe00be84568a6867111c9a68c9c44fdcffe6` | Apache-2.0 | quantized checkpoint |
| [`cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`](https://huggingface.co/cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit) | `5c5db8a7aeabb70b27923ef56536aa5343ecbb5b` | Apache-2.0 | quantized checkpoint |
| [`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4) | `5557756b8dce33ac72f2bd702b11729fdba3b839` | Apache-2.0 | quantized checkpoint; source of the `-dq` / `-dqfused` controls |
| [`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic) | `ed35d7abe5d940da41b4ff06eb482feb0be8cb44` | Apache-2.0 | quantized checkpoint |
| [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | `c099eb48e663fd284577b04978a94ffccb261841` | Apache-2.0 | BF16 GGUF (engine control and GGUF reference), UD-Q4_K_M, UD-Q4_K_XL |
| [`cis-lmu/glotlid`](https://huggingface.co/cis-lmu/glotlid) `model_v3.bin` | `e9592e0a9bc3b6f2a946de94faaa188d1dd6f522` | Apache-2.0 plus notices (see the repository's LICENSE) | language identification of replies (`lid.py`) |

## Evaluation data (`build_data.py`)

`data/*.jsonl` are rebuilt from these releases and are not part of this repository. Every row records its source,
item id, dataset revision and licence.

| dataset | revision | licence | used for |
|---|---|---|---|
| [`google/wmt24pp`](https://huggingface.co/datasets/google/wmt24pp) | `fd7405c06494bc66a57b25f55d217a72f96e60dc` | Apache-2.0 | 60 reference documents per language; translation prompts |
| [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele) | `c8e56b6fb6e58e7000e648ffb8828375ac7c059b` | CC-BY-SA-4.0 | multiple choice, 300 items in 30 languages |
| [`CohereLabs/Global-MMLU-Lite`](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite) | `36c2fd756f19ccf13a9a96c8e53ccecc02192b8b` | Apache-2.0 | multiple choice, 400 items in 13 languages |
| [`CohereLabs/include-base-44`](https://huggingface.co/datasets/CohereLabs/include-base-44) | `d2e1f6015f67a43c02a9a68db98e2298e2d6a660` | Apache-2.0 | multiple choice, up to 250 items in 23 languages |
| [`juletxara/mgsm`](https://huggingface.co/datasets/juletxara/mgsm) | `b2f13d426afe3be8d69a7e739b36724db8b66bbc` | CC-BY-SA-4.0 (GSM8K, from which MGSM is translated: MIT) | 250 math problems in 11 languages |
| [`CohereLabs/aya_evaluation_suite`](https://huggingface.co/datasets/CohereLabs/aya_evaluation_suite) | `e69f652e99144bf9e5019caa6c940fa1e9a24ba3` | Apache-2.0; the Dolly subsets derive from [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC-BY-SA-3.0) | instruction prompts for the ten added languages |
| ML-SpecBench prompt set ([`Cis-Labs/ML-SpecBench`](https://huggingface.co/datasets/Cis-Labs/ML-SpecBench), sha256 `7c144e94…`) | | Apache-2.0 sources; Dolly-derived rows CC-BY-SA-3.0 | chat prompts of the 20 ML-SpecBench languages, built from [`CohereLabs/m-ArenaHard`](https://huggingface.co/datasets/CohereLabs/m-ArenaHard) @ `ab393a96cd0b134a1acfa96e080af31e5e73a393` (Apache-2.0; translations of arena-hard-auto v0.1 prompts, Apache-2.0), the Aya Evaluation Suite above, [`CohereLabs/Global-MMLU`](https://huggingface.co/datasets/CohereLabs/Global-MMLU) @ `0e619dbeb34206cd48705a1a0ea7fb21cae09993` (Apache-2.0; MMLU: MIT) and WMT24++ |

## Software

| software | version | licence | use |
|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | 0.34.0 (commit `62d4bc3`) | Apache-2.0 | serving, sampling, teacher-forced scoring |
| [compressed-tensors](https://github.com/vllm-project/compressed-tensors) | 0.17.0 (pinned by vLLM 0.34.0) | Apache-2.0 | NVFP4 decompression in `dequant_redhat.py` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | b12864 (commit `2924a0e`) | MIT | GGUF scoring (`gguf/score.cpp` links libllama) and generation (`llama-server`); cloned by `gguf/build.sh` |
| [fastText](https://github.com/facebookresearch/fastText) | as installed by `run_audit.sh` | MIT | runs the GlotLID model |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.14.0+cu130 (installed with vLLM) | BSD-style (see its LICENSE) | runtime, `dequant_redhat.py` |
| [Transformers](https://github.com/huggingface/transformers), [huggingface_hub](https://github.com/huggingface/huggingface_hub), [safetensors](https://github.com/huggingface/safetensors) | as installed with vLLM 0.34.0 | Apache-2.0 | tokenizers and chat templates, downloads, weight files |
| [NumPy](https://github.com/numpy/numpy), [pandas](https://github.com/pandas-dev/pandas), [PyArrow](https://github.com/apache/arrow), [Matplotlib](https://github.com/matplotlib/matplotlib) | as installed | BSD-3-Clause / BSD-3-Clause / Apache-2.0 / Matplotlib licence (PSF-based) | analysis, tables, figures |
| [uv](https://github.com/astral-sh/uv) | as installed by `setup_vm.sh` | Apache-2.0 or MIT | environment setup |

The language set follows ML-SpecBench, which assigns resource classes after Joshi et al. (2020), "The State and Fate of
Linguistic Diversity and Inclusion in the NLP World" (ACL 2020).
