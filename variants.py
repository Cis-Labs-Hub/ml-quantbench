"""Checkpoints audited by ML-QuantBench v1, pinned 2026-11-30. Chosen by 30-day downloads among the quantized
derivatives of each base model that run on a CUDA GPU (MLX builds are Apple-only and out of scope; abliterated /
fine-tuned derivatives are excluded: they change the weights beyond quantization).

dl30 = Hugging Face 30-day downloads on 2026-11-30 (repo level; GGUF repos hold many files).
"""
BASES = {
    "qwen38": dict(model="Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0", dl30=5_121_847),
    "gemma4": dict(model="google/gemma-4-26B-A4B-it", revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52", dl30=4_135_807),
}

# name -> base, runtime, repo, revision, extra (vLLM kwargs / GGUF file), dl30
VARIANTS = {
    # ---- Qwen3.8-27B (dense)
    "qwen38-bf16": dict(base="qwen38", runtime="vllm", repo="Qwen/Qwen3.8-27B",
                        revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0", dl30=5_121_847, fmt="BF16 (reference)"),
    "qwen38-fp8": dict(base="qwen38", runtime="vllm", repo="Qwen/Qwen3.8-27B-FP8",
                       revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81", dl30=6_593_529, fmt="FP8 block (official)"),
    "qwen38-unsloth-nvfp4": dict(base="qwen38", runtime="vllm", repo="unsloth/Qwen3.8-27B-NVFP4",
                                 revision="f0b7c9e722f5565102fff8481c99e4d86ae099c7", dl30=2_023_552, fmt="NVFP4 (compressed-tensors)"),
    "qwen38-cyankiwi-awq": dict(base="qwen38", runtime="vllm", repo="cyankiwi/Qwen3.8-27B-AWQ-INT4",
                                revision="e3a700906e6a73ba4290b1873dc2ba8198527ab5", dl30=876_621, fmt="AWQ INT4 (compressed-tensors)"),
    "qwen38-radixark-nvfp4": dict(base="qwen38", runtime="vllm", repo="RadixArk/Qwen3.8-27B-NVFP4",
                                  revision="319f741cce68d7914884900c138a1fbb70a42f30", dl30=660_806, fmt="NVFP4 (ModelOpt)"),
    "qwen38-nvidia-nvfp4": dict(base="qwen38", runtime="vllm", repo="nvidia/Qwen3.8-27B-NVFP4",
                                revision="482ca0f3832238542f8f5295dde86b5f22711d80", dl30=370_283, fmt="NVFP4 (ModelOpt)"),
    # GGUF: compared with the BF16 GGUF of the same repo run through the same llama.cpp build (gguf-bf16)
    "qwen38-gguf-bf16": dict(base="qwen38", runtime="gguf", repo="unsloth/Qwen3.8-27B-GGUF",
                             revision="4af51b3542f775b0a8e4b310bfb3f17e01c306c9", dl30=8_547_607,
                             fmt="GGUF BF16 (llama.cpp reference)", file="BF16/Qwen3.8-27B-BF16-0000*-of-00002.gguf"),
    "qwen38-unsloth-udq4km": dict(base="qwen38", runtime="gguf", repo="unsloth/Qwen3.8-27B-GGUF",
                                  revision="4af51b3542f775b0a8e4b310bfb3f17e01c306c9", dl30=8_547_607,
                                  fmt="GGUF UD-Q4_K_M", file="Qwen3.8-27B-UD-Q4_K_M.gguf"),
    "qwen38-unsloth-udq4kxl": dict(base="qwen38", runtime="gguf", repo="unsloth/Qwen3.8-27B-GGUF",
                                   revision="4af51b3542f775b0a8e4b310bfb3f17e01c306c9", dl30=8_547_607,
                                   fmt="GGUF UD-Q4_K_XL (recommended on the card)", file="Qwen3.8-27B-UD-Q4_K_XL.gguf"),
    # ---- Gemma-4-26B-A4B-it (MoE, 4B active)
    "gemma4-bf16": dict(base="gemma4", runtime="vllm", repo="google/gemma-4-26B-A4B-it",
                        revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52", dl30=4_135_807, fmt="BF16 (reference)"),
    "gemma4-nvidia-nvfp4": dict(base="gemma4", runtime="vllm", repo="nvidia/Gemma-4-26B-A4B-NVFP4",
                                revision="a19cfe00be84568a6867111c9a68c9c44fdcffe6", dl30=1_764_569, fmt="NVFP4 (ModelOpt)"),
    "gemma4-cyankiwi-awq": dict(base="gemma4", runtime="vllm", repo="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
                                revision="5c5db8a7aeabb70b27923ef56536aa5343ecbb5b", dl30=1_103_804, fmt="AWQ INT4 (compressed-tensors)"),
    "gemma4-redhat-nvfp4": dict(base="gemma4", runtime="vllm", repo="RedHatAI/gemma-4-26B-A4B-it-NVFP4",
                                revision="5557756b8dce33ac72f2bd702b11729fdba3b839", dl30=837_220, fmt="NVFP4 (compressed-tensors)"),
    "gemma4-redhat-fp8": dict(base="gemma4", runtime="vllm", repo="RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic",
                              revision="ed35d7abe5d940da41b4ff06eb482feb0be8cb44", dl30=815_468, fmt="FP8 dynamic (compressed-tensors)"),
    "gemma4-gguf-bf16": dict(base="gemma4", runtime="gguf", repo="unsloth/gemma-4-26B-A4B-it-GGUF",
                             revision="c099eb48e663fd284577b04978a94ffccb261841", dl30=5_231_298,
                             fmt="GGUF BF16 (llama.cpp reference)", file="BF16/gemma-4-26B-A4B-it-BF16-0000*-of-00002.gguf"),
    "gemma4-unsloth-udq4km": dict(base="gemma4", runtime="gguf", repo="unsloth/gemma-4-26B-A4B-it-GGUF",
                                  revision="c099eb48e663fd284577b04978a94ffccb261841", dl30=5_231_298,
                                  fmt="GGUF UD-Q4_K_M", file="gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"),
    "gemma4-unsloth-udq4kxl": dict(base="gemma4", runtime="gguf", repo="unsloth/gemma-4-26B-A4B-it-GGUF",
                                   revision="c099eb48e663fd284577b04978a94ffccb261841", dl30=5_231_298,
                                   fmt="GGUF UD-Q4_K_XL (recommended on the card)", file="gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"),
}

# ---- follow-up control run (run_followup.sh): derived variants. Results live in results/<name>/ like any other
# variant; a name is "<checkpoint>[@<tag>]". The checkpoint part is a key of VARIANTS or DERIVED; the tag changes only
# the runtime configuration, never the weights.
TAGS = {
    # explicit BF16 KV cache. vLLM 0.34.0 otherwise takes the KV dtype from the checkpoint: ModelOpt
    # kv_cache_quant_algo=FP8 (RadixArk-Qwen, nvidia-Gemma; resolve_kv_cache_dtype_string) or a compressed-tensors
    # kv_cache_scheme (unsloth-Qwen; Attention.__init__ forces "fp8" when the dtype is "auto"). An explicit dtype wins
    # in both code paths (vllm/utils/torch_utils.py resolve_kv_cache_dtype_string returns any non-"auto" value as is;
    # vllm/model_executor/layers/attention/attention.py only overrides "auto").
    "kvbf16": dict(vllm_kwargs={"kv_cache_dtype": "bfloat16"}, what="BF16 KV cache instead of the checkpoint's FP8"),
    # weight-only execution of an NVFP4 W4A4 checkpoint: Marlin FP4 GEMMs take BF16 activations, so activation
    # quantization is switched off while weights and vLLM's fused-scale handling stay exactly as in the W4A4 run
    "w4a16": dict(vllm_kwargs={"linear_backend": "marlin", "moe_backend": "marlin"},
                  what="NVFP4 weights through Marlin (BF16 activations)"),
    # same configuration as the first run, scored on regenerated BF16 samples (only if work/<base>/samples.jsonl
    # was lost and the regenerated samples are not identical to the first run's)
    "regen": dict(vllm_kwargs={}, what="first-run configuration on regenerated samples"),
}

# Offline dequantizations of RedHat's Gemma NVFP4 checkpoint to plain BF16 safetensors (dequant_redhat.py), run by
# vLLM as unquantized models. "dq" uses each projection's own NVFP4 global scale (pure weight-quantization error);
# "dqfused" applies vLLM 0.34.0's rule for fused layers (q/k/v and dense gate/up share the max global scale, MoE
# w1/w3 share w1's), so dqfused - dq isolates the fused-scale handling and W4A4 - w4a16 the activation quantization.
DERIVED = {
    "gemma4-redhat-nvfp4-dq": dict(base="gemma4", runtime="vllm", source="gemma4-redhat-nvfp4", scale_rule="exact",
                                   fmt="RedHat NVFP4 weights dequantized to BF16 (per-projection scales)"),
    "gemma4-redhat-nvfp4-dqfused": dict(base="gemma4", runtime="vllm", source="gemma4-redhat-nvfp4",
                                        scale_rule="vllm_fused",
                                        fmt="RedHat NVFP4 weights dequantized to BF16 (vLLM fused-scale rule)"),
}


def split_name(name):
    """'qwen38-radixark-nvfp4@kvbf16' -> ('qwen38-radixark-nvfp4', 'kvbf16'); no tag -> (name, None)."""
    ckpt, _, tag = name.partition("@")
    if tag and tag not in TAGS:
        raise ValueError(f"unknown variant tag {tag!r} in {name!r}")
    if ckpt not in VARIANTS and ckpt not in DERIVED:
        raise ValueError(f"unknown checkpoint {ckpt!r} in {name!r}")
    return ckpt, (tag or None)


def tagged(ckpt, tag):
    name = f"{ckpt}@{tag}" if tag else ckpt
    split_name(name)
    return name


def info(name):
    """Merged description of a (possibly tagged or derived) variant name."""
    ckpt, tag = split_name(name)
    d = dict(VARIANTS.get(ckpt) or DERIVED[ckpt])
    d["checkpoint"], d["tag"] = ckpt, tag
    d["vllm_kwargs"] = dict(TAGS[tag]["vllm_kwargs"]) if tag else {}
    return d


def is_reference(name):
    """BF16 references (vLLM or GGUF); their 'gap' vs English is a ratio of noise (README.md, Controls: V7)."""
    return split_name(name)[0].endswith("-bf16")
