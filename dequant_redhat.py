"""Dequantize RedHat's Gemma 4 NVFP4 checkpoint (compressed-tensors nvfp4-pack-quantized) to plain BF16 safetensors in
the layout of google/gemma-4-26B-A4B-it, so vLLM runs it as an unquantized model (README.md, Controls: V6). Runs on the GPU machine,
GPU if present (CPU works, slower); needs only torch + safetensors (+ compressed-tensors, pinned by vLLM 0.34.0).

  python dequant_redhat.py --src-repo RedHatAI/gemma-4-26B-A4B-it-NVFP4 --src-rev REV \
      --ref-repo google/gemma-4-26B-A4B-it --ref-rev REV --out-root dq      # resolves (downloads) both
  python dequant_redhat.py --src <RedHat snapshot dir> --ref <google BF16 snapshot dir> --out-root ...   # local dirs

Expected tensor names: RedHatAI/gemma-4-26B-A4B-it-NVFP4@5557756's safetensors header (read over HTTP,
fixtures/redhat_gemma4_nvfp4_header.json) has 11,725 quantized modules: 30 x q/k/o, 25 x v (layers 5, 11, 17, 23, 29
are k_eq_v), 30 x mlp gate/up/down, 30 x 128 experts x gate/up/down, each with weight_packed / weight_scale /
weight_global_scale / input_global_scale; one model.safetensors. Repos are resolved here with snapshot_download (which
downloads what is missing; a missing, empty or mangled directory would otherwise make Path.glob return nothing
silently), and the script stops with a clear message if a directory has no safetensors or no quantized module.

Scale rules (w = fp4 * float(weight_scale) / global_scale; compressed-tensors stores the global scale as a divisor):
  exact       every projection with its own weight_global_scale: the checkpoint's weight-quantization error alone
  vllm_fused  the scale vLLM 0.34.0 actually applies when it fuses projections:
                - fused linears (q/k/v -> qkv_proj, dense mlp gate/up -> gate_up_proj) use the MAX stored global scale
                  of the partitions (compressed_tensors_w4a4_nvfp4.py, process_weights_after_loading:
                  `layer.weight_global_scale.max()`, warning "In NVFP4 linear, the weight global scale is different")
                - MoE w13 (expert gate + up) uses w1's, i.e. gate's, scale for both (compressed_tensors_moe_w4a4_nvfp4.py:
                  `w13_weight_global_scale[:, 0]`)
                - o_proj, down_proj and expert down_proj are not fused: own scale
              k_eq_v full-attention layers have no v_proj; vLLM loads k into both K and V slots, so max(q, k) applies.
The decompression itself is compressed-tensors' own NVFP4PackedCompressor.decompress (0.17.0, the version vLLM 0.34.0
pins); a local re-implementation cross-checks it on the first tensor and replaces it if the import fails.

Self-validation against the google BF16 weights (the checkpoint RedHat quantized): every dequantized tensor's
relative error ||W_dq - W||/||W|| is reported per projection kind; the expert gate/up order inside google's fused
experts.gate_up_proj [E, 2I, H] is chosen by that error and must be unambiguous. The run aborts (exit 1, no output)
if the exact-rule median relative error exceeds --max-rel-err (FP4 with FP8 block scales gives roughly 0.1).
Writes <out-root>/<name>/ (config, tokenizer, shards, index) per rule and <out-root>/dequant_report.json.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
GROUP = 16
EXPERT = re.compile(r"^(.*\.layers\.\d+)\.experts\.(\d+)\.(gate|up|down)_proj$")
LAYER = re.compile(r"^(.*\.layers\.\d+)\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj$")


def manual_dequant(packed, scale, global_scale, dtype=torch.bfloat16):
    """uint8 [rows, cols/2] (low nibble = even column) x fp8 [rows, cols/16] / global scale -> dtype [rows, cols]."""
    lut = torch.tensor(E2M1, dtype=torch.float32, device=packed.device)
    nib = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(packed.shape[0], -1)
    vals = lut[(nib & 0x07).long()] * (1.0 - 2.0 * ((nib >> 3) & 1).float())
    s = scale.float().repeat_interleave(GROUP, dim=1) / float(global_scale)
    return (vals * s).to(dtype)


def ct_dequant_fn():
    try:
        from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
        import compressed_tensors
    except Exception as e:  # noqa: BLE001
        return None, f"compressed-tensors unavailable ({e}); local implementation"

    def f(packed, scale, global_scale, dtype=torch.bfloat16):
        gs = torch.tensor([float(global_scale)], dtype=torch.float32, device=packed.device)
        out = NVFP4PackedCompressor.decompress({"weight_packed": packed, "weight_scale": scale,
                                                "weight_global_scale": gs}, None)
        return out["weight"].to(dtype)
    return f, f"compressed-tensors {compressed_tensors.__version__} NVFP4PackedCompressor.decompress"


def fused_groups(prefixes):
    """vLLM 0.34.0 fusion of the quantized projections: list of (kind, [prefixes], rule) with rule 'max' or 'first'."""
    by_layer = defaultdict(dict)
    experts = defaultdict(dict)
    for p in prefixes:
        m = EXPERT.match(p)
        if m:
            experts[(m.group(1), int(m.group(2)))][m.group(3)] = p
            continue
        m = LAYER.match(p)
        if m:
            by_layer[m.group(1)][m.group(3)] = p
    groups = []
    for layer, d in sorted(by_layer.items()):
        qkv = [d[x] for x in ("q", "k", "v") if x in d]
        if qkv:
            groups.append(("qkv_proj", qkv, "max"))
        gu = [d[x] for x in ("gate", "up") if x in d]
        if gu:
            groups.append(("gate_up_proj", gu, "max"))
        for x in ("o", "down"):
            if x in d:
                groups.append((f"{x}_proj", [d[x]], "max"))
    for (layer, e), d in sorted(experts.items()):
        if "gate" in d and "up" in d:
            groups.append(("experts.w13", [d["gate"], d["up"]], "first"))   # w13_weight_global_scale[:, 0] = gate's
        if "down" in d:
            groups.append(("experts.w2", [d["down"]], "max"))
    return groups


def effective_scales(groups, gs, rule):
    """global scale applied to each projection under a rule; gs: prefix -> stored weight_global_scale."""
    eff = {}
    for _, members, how in groups:
        for p in members:
            if rule == "exact":
                eff[p] = gs[p]
            else:
                eff[p] = max(gs[m] for m in members) if how == "max" else gs[members[0]]
    return eff


class Src:
    """tensors of a safetensors snapshot directory by name"""

    def __init__(self, d: Path, what="checkpoint"):
        from safetensors import safe_open
        self.files = {}
        self.where = {}
        if not d.is_dir():
            raise SystemExit(f"[dq] {what} directory {str(d)!r} does not exist")
        found = sorted(d.glob("*.safetensors"))
        if not found:
            raise SystemExit(f"[dq] no *.safetensors in the {what} directory {d} (contents: "
                             f"{sorted(x.name for x in d.iterdir())[:10]})")
        for f in found:
            h = safe_open(str(f), framework="pt")
            self.files[f.name] = h
            for k in h.keys():
                self.where[k] = f.name

    def __contains__(self, k):
        return k in self.where

    def get(self, k):
        return self.files[self.where[k]].get_tensor(k)


def rel_err(a, b):
    a, b = a.float(), b.float()
    return float(torch.linalg.vector_norm(a - b) / torch.clamp(torch.linalg.vector_norm(b), min=1e-30))


def run(a):
    t0 = time.time()
    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    rules = [r for r in a.rules.split(",") if r]
    names = [n for n in a.names.split(",") if n]
    assert len(rules) == len(names) and set(rules) <= {"exact", "vllm_fused"}, (rules, names)
    src, ref = Src(a.src, "--src (RedHat NVFP4)"), Src(a.ref, "--ref (google BF16)")
    print(f"[dq] src {a.src}: {len(src.files)} files, {len(src.where)} tensors; ref {a.ref}: {len(ref.files)} files, "
          f"{len(ref.where)} tensors", flush=True)
    ct, how = ct_dequant_fn()
    print(f"[dq] device {dev}; decompression: {how}", flush=True)
    prefixes = sorted(k[: -len(".weight_packed")] for k in src.where if k.endswith(".weight_packed"))
    if not prefixes:
        raise SystemExit(f"[dq] no quantized module (*.weight_packed) among the {len(src.where)} tensors of {a.src}; "
                         f"examples: {sorted(src.where)[:5]}")
    missing = [p for p in prefixes if p + ".weight_scale" not in src or p + ".weight_global_scale" not in src]
    if missing:
        raise SystemExit(f"[dq] {len(missing)} quantized modules lack weight_scale / weight_global_scale: {missing[:3]}")
    gs = {p: float(src.get(p + ".weight_global_scale").float().reshape(-1)[0]) for p in prefixes}
    igs = {p: float(src.get(p + ".input_global_scale").float().reshape(-1)[0]) for p in prefixes
           if p + ".input_global_scale" in src}
    groups = fused_groups(prefixes)
    covered = {p for _, m, _ in groups for p in m}
    if covered != set(prefixes):
        raise SystemExit(f"unrecognised quantized modules: {sorted(set(prefixes) - covered)[:5]}")
    eff = {r: effective_scales(groups, gs, r) for r in rules}
    report = {"src": str(a.src), "ref": str(a.ref), "decompression": how, "rules": dict(zip(names, rules)),
              "quantized_modules": len(prefixes), "fused_scale_mismatch": {}, "input_scale_mismatch": {}}
    for kind, members, how_ in groups:
        if len(members) < 2:
            continue
        r = [gs[p] / (max(gs[m] for m in members) if how_ == "max" else gs[members[0]]) for p in members]
        d = report["fused_scale_mismatch"].setdefault(kind, {"groups": 0, "mismatched": 0, "min_ratio": 1.0,
                                                             "max_ratio": 1.0})
        d["groups"] += 1
        d["mismatched"] += int(any(abs(x - 1) > 1e-6 for x in r))
        d["min_ratio"], d["max_ratio"] = min(d["min_ratio"], *r), max(d["max_ratio"], *r)
        if all(p in igs for p in members):
            ri = [igs[p] / max(igs[m] for m in members) for p in members]
            di = report["input_scale_mismatch"].setdefault(kind, {"groups": 0, "mismatched": 0, "min_ratio": 1.0})
            di["groups"] += 1
            di["mismatched"] += int(any(abs(x - 1) > 1e-6 for x in ri))
            di["min_ratio"] = min(di["min_ratio"], *ri)
    print("[dq] fused weight-scale ratios (applied/own):", json.dumps(report["fused_scale_mismatch"]), flush=True)

    def deq(p, scale_):
        packed = src.get(p + ".weight_packed").to(dev)
        sc = src.get(p + ".weight_scale").to(dev)
        if ct is not None:
            return ct(packed, sc, scale_)
        return manual_dequant(packed, sc, scale_)

    # cross-check compressed-tensors against the local implementation on the first module
    if ct is not None:
        p0 = prefixes[0]
        x = ct(src.get(p0 + ".weight_packed").to(dev), src.get(p0 + ".weight_scale").to(dev), gs[p0]).float()
        y = manual_dequant(src.get(p0 + ".weight_packed").to(dev), src.get(p0 + ".weight_scale").to(dev), gs[p0]).float()
        diff = float((x - y).abs().max() / max(float(y.abs().max()), 1e-30))
        report["ct_vs_local_max_rel_diff"] = diff
        if diff > 1e-2:
            print(f"[dq] compressed-tensors and local dequantization disagree ({diff:.3g}); using local", flush=True)
            ct = None
            report["decompression"] = "local (compressed-tensors disagreed)"

    # target layout: google's tensor names and shards
    idx = json.loads((a.ref / "model.safetensors.index.json").read_text())["weight_map"]
    direct = {}                                   # google name -> prefix
    experts = defaultdict(dict)                   # (layer, kind) -> {e: {gate/up/down: prefix}}
    for p in prefixes:
        m = EXPERT.match(p)
        if m:
            experts[m.group(1)].setdefault(int(m.group(2)), {})[m.group(3)] = p
        else:
            direct[p + ".weight"] = p
    for n in direct:
        if n not in idx:
            raise SystemExit(f"{n} has no counterpart in the BF16 checkpoint")
    # gate/up order of google's fused experts: decided on the first layer by error against BF16
    order = None
    if experts:
        lay = sorted(experts)[0]
        g_ref = ref.get(f"{lay}.experts.gate_up_proj").to(dev)
        e0 = experts[lay][0]
        G, U = deq(e0["gate"], gs[e0["gate"]]), deq(e0["up"], gs[e0["up"]])
        err_gu, err_ug = rel_err(torch.cat([G, U]), g_ref[0]), rel_err(torch.cat([U, G]), g_ref[0])
        order = ("gate", "up") if err_gu < err_ug else ("up", "gate")
        report["expert_gate_up_order"] = {"chosen": order, "err_gate_up": err_gu, "err_up_gate": err_ug}
        if min(err_gu, err_ug) > 0.5 or max(err_gu, err_ug) < 1.5 * min(err_gu, err_ug):
            raise SystemExit(f"expert gate/up order ambiguous: {report['expert_gate_up_order']}")
        print(f"[dq] experts.gate_up_proj order {order} (rel err {err_gu:.3f} vs {err_ug:.3f})", flush=True)
        del g_ref

    errs = {r: defaultdict(list) for r in rules}

    def build(name, rule):
        """BF16 tensor for a google tensor name under a rule, or None if it is not a quantized one."""
        if name in direct:
            p = direct[name]
            w = deq(p, eff[rule][p])
            kind = LAYER.match(p).group(3) + "_proj" if LAYER.match(p) else "other"
            return w, kind
        m = re.match(r"^(.*\.layers\.\d+)\.experts\.(gate_up_proj|down_proj)$", name)
        if m and m.group(1) in experts:
            E = experts[m.group(1)]
            if m.group(2) == "gate_up_proj":
                w = torch.stack([torch.cat([deq(E[e][order[0]], eff[rule][E[e][order[0]]]),
                                            deq(E[e][order[1]], eff[rule][E[e][order[1]]])]) for e in sorted(E)])
                return w, "experts.gate_up"
            w = torch.stack([deq(E[e]["down"], eff[rule][E[e]["down"]]) for e in sorted(E)])
            return w, "experts.down"
        return None

    total_bytes = sum((a.ref / f).stat().st_size for f in set(idx.values()))
    free = shutil.disk_usage(a.out_root if a.out_root.exists() else a.out_root.parent).free
    if free < len(rules) * total_bytes * 1.05 + 10e9:
        keep = 1 if free >= total_bytes * 1.05 + 10e9 else 0
        print(f"[dq] disk: {free / 1e9:.0f} GB free, {total_bytes / 1e9:.0f} GB per output; writing {keep} of "
              f"{len(rules)} outputs", flush=True)
        rules, names = rules[:keep], names[:keep]
        if not rules:
            raise SystemExit("not enough disk for any output")
    outs = {r: a.out_root / n for r, n in zip(rules, names)}
    for d in outs.values():
        tmp = d.with_name(d.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    shards = defaultdict(list)
    for k, f in idx.items():
        shards[f].append(k)
    from safetensors.torch import save_file
    used_src = set()
    same_as_ref = {"identical": 0, "different": 0, "max_abs_diff": 0.0}
    for f, keys in sorted(shards.items()):
        data = {r: {} for r in rules}
        for k in sorted(keys):
            built = {r: build(k, r) for r in rules}
            if built[rules[0]] is not None:
                ref_w = ref.get(k).to(dev)
                if list(ref_w.shape) != list(built[rules[0]][0].shape):
                    raise SystemExit(f"{k}: shape {list(built[rules[0]][0].shape)} != BF16 {list(ref_w.shape)}")
                for r in rules:
                    w, kind = built[r]
                    errs[r][kind].append(rel_err(w, ref_w))
                    data[r][k] = w.to("cpu").contiguous()
                del ref_w
                continue
            # not quantized: RedHat's own copy if it has one (checked against google's), else google's
            if k in src:
                t = src.get(k)
                g = ref.get(k)
                diff = float((t.float() - g.float()).abs().max()) if t.shape == g.shape else float("inf")
                same_as_ref["identical" if diff == 0 else "different"] += 1
                same_as_ref["max_abs_diff"] = max(same_as_ref["max_abs_diff"], diff)
                used_src.add(k)
            else:
                t = ref.get(k)
            for r in rules:
                data[r][k] = t
        for r in rules:
            save_file(data[r], str(outs[r].with_name(outs[r].name + ".tmp") / f), metadata={"format": "pt"})
        print(f"[dq] {f}: {len(keys)} tensors written for {rules} ({time.time() - t0:.0f}s)", flush=True)
        del data
    report["unquantized_tensors_vs_bf16"] = same_as_ref
    leftover = [k for k in src.where if k not in used_src and not any(k.startswith(p + ".") for p in prefixes)]
    report["src_tensors_not_used"] = leftover[:20]
    report["src_tensors_not_used_count"] = len(leftover)
    report["rel_err_vs_bf16"] = {names[rules.index(r)]: {kind: {"n": len(v), "median": float(np.median(v)),
                                                                "max": float(np.max(v))}
                                                         for kind, v in errs[r].items()} for r in rules}
    med = float(np.median([x for v in errs[rules[0]].values() for x in v])) if errs[rules[0]] else float("nan")
    report["median_rel_err_first_rule"] = med
    print("[dq] relative error vs BF16:", json.dumps(report["rel_err_vs_bf16"]), flush=True)
    if rules[0] == "exact" and not med <= a.max_rel_err:
        for d in outs.values():
            shutil.rmtree(d.with_name(d.name + ".tmp"), ignore_errors=True)
        (a.out_root / "dequant_report.json").write_text(json.dumps(report, indent=1))
        raise SystemExit(f"median relative error {med:.3f} > {a.max_rel_err}: dequantization is wrong, nothing written")
    for r, d in outs.items():
        tmp = d.with_name(d.name + ".tmp")
        for fn in a.ref.iterdir():
            if fn.is_file() and not fn.name.endswith(".safetensors") and not fn.name.startswith("."):
                shutil.copy(fn.resolve(), tmp / fn.name)
        cfg = json.loads((tmp / "config.json").read_text())
        if "quantization_config" in cfg:
            raise SystemExit("reference config is quantized?")
        (tmp / "dequant_report.json").write_text(json.dumps({**report, "rule": r}, indent=1))
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
    report["seconds"] = round(time.time() - t0, 1)
    report["written"] = {n: str(outs[r]) for r, n in zip(rules, names)}
    (a.out_root / "dequant_report.json").write_text(json.dumps(report, indent=1))
    print(f"[dq] done in {report['seconds']} s: {report['written']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, help="RedHat NVFP4 snapshot directory")
    ap.add_argument("--ref", type=Path, help="google BF16 snapshot directory")
    ap.add_argument("--src-repo"); ap.add_argument("--src-rev")
    ap.add_argument("--ref-repo"); ap.add_argument("--ref-rev")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--rules", default="exact,vllm_fused")
    ap.add_argument("--names", default="gemma4-redhat-nvfp4-dq,gemma4-redhat-nvfp4-dqfused")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-rel-err", type=float, default=0.35)
    a = ap.parse_args()
    for side in ("src", "ref"):
        repo, rev = getattr(a, f"{side}_repo"), getattr(a, f"{side}_rev")
        if getattr(a, side) is None:
            if not repo:
                ap.error(f"--{side} or --{side}-repo is required")
            setattr(a, side, resolve(repo, rev))
    a.out_root.mkdir(parents=True, exist_ok=True)
    run(a)


def resolve(repo, rev):
    """Snapshot directory of repo@rev with its weights, downloading what is missing (no-op when cached)."""
    from huggingface_hub import snapshot_download
    t = time.time()
    d = Path(snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt",
                                                                    "*.model", "tokenizer*"]))
    print(f"[dq] {repo}@{(rev or '')[:7]} -> {d} ({len(list(d.glob('*.safetensors')))} safetensors, "
          f"{time.time() - t:.0f}s)", flush=True)
    return d


if __name__ == "__main__":
    sys.exit(main())
