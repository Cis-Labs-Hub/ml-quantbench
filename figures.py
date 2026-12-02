"""ML-QuantBench figures. Deterministic: every value is computed from the raw results with the functions of checks.py
and the seeded bootstrap restarted for each base model, as in analyze.py --pooled and tables.py, so the figures agree
with the tables.

  fig3_quant_divergence_vs_memory   non-English KL vs bits per weight, one point per quantized checkpoint
  fig4_quant_calibration            difference in differences of the non-English penalty, calibration contrasts
  fig5_quant_language_tail          per-language KL / major-language median, instruct prompts only
  fig6_quant_accuracy_vs_flips      per-cell accuracy change and answer-flip rate vs KL, Global-MMLU-Lite

Follow-up runs: pass --followup DIR (the run_followup.sh results merged with run 1's). fig3 then plots every checkpoint
on a 16-bit KV cache: the three checkpoints that declare an FP8 KV cache (vLLM's default for them) are drawn with
their @kvbf16 rescoring, all others as run 1 measured them (BF16 KV in vLLM, F16 in llama.cpp). fig4 gains the
KV-controlled contrasts. Without --followup the figures show run 1 only, KV cache as served. Run-1 numbers do not
change either way (same seeded resamples).

Usage: python figures.py [--results results_raw] [--followup DIR] [--out figures]
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE

sys.path.insert(0, str(HERE))
import checks as C  # noqa: E402
from langs import CODES, INFO  # noqa: E402

OUT = HERE / "figures"
SOURCE = "ML-QuantBench, Cis Labs 2026"
INK, PAPER, STONE, MUTED = "#0B0B0C", "#FAF9F6", "#D9D4C7", "#6F6A60"
DEEP, ACCENT, OCHRE = "#173885", "#3D63DD", "#B8741A"

FMT = {  # format family: colour, marker
    "FP8": (INK, "D"), "NVFP4": (OCHRE, "^"), "AWQ": (DEEP, "s"), "GGUF Q4_K": (ACCENT, "o")}
LABEL = {  # short direct label, format family
    "qwen38-fp8": ("Qwen FP8 (official)", "FP8"),
    "qwen38-unsloth-nvfp4": ("unsloth NVFP4", "NVFP4"),
    "qwen38-cyankiwi-awq": ("cyankiwi AWQ", "AWQ"),
    "qwen38-radixark-nvfp4": ("RadixArk NVFP4", "NVFP4"),
    "qwen38-nvidia-nvfp4": ("nvidia NVFP4", "NVFP4"),
    "qwen38-unsloth-udq4km": ("unsloth UD-Q4_K_M", "GGUF Q4_K"),
    "qwen38-unsloth-udq4kxl": ("unsloth UD-Q4_K_XL", "GGUF Q4_K"),
    "gemma4-nvidia-nvfp4": ("nvidia NVFP4", "NVFP4"),
    "gemma4-cyankiwi-awq": ("cyankiwi AWQ", "AWQ"),
    "gemma4-redhat-nvfp4": ("RedHatAI NVFP4", "NVFP4"),
    "gemma4-redhat-fp8": ("RedHatAI FP8 dynamic", "FP8"),
    "gemma4-unsloth-udq4km": ("unsloth UD-Q4_K_M", "GGUF Q4_K"),
    "gemma4-unsloth-udq4kxl": ("unsloth UD-Q4_K_XL", "GGUF Q4_K"),
}
BASE_NAME = {"qwen38": "Qwen3.8-27B", "gemma4": "Gemma-4-26B-A4B"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10.5,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": STONE, "axes.linewidth": 0.8, "axes.unicode_minus": True,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "svg.fonttype": "path", "svg.hashsalt": "serving-report",
})


# ------------------------------------------------------------------------------------------------------------ frame
def frame(fig, title, subtitle, legend_handles=None, axes_top=True, ncol=None):
    h = fig.get_figheight()
    subtitle = "\n".join(textwrap.fill(p, width=int(fig.get_figwidth() * 11.6)) for p in subtitle.split("\n"))
    y = 0.16
    fig.text(0.03, 1 - y / h, title, ha="left", va="top", fontsize=14.5, fontweight="bold", linespacing=1.25)
    y += 0.255 * (title.count("\n") + 1) + 0.10
    fig.text(0.03, 1 - y / h, subtitle, ha="left", va="top", fontsize=10, color=MUTED, linespacing=1.45)
    y += 0.205 * (subtitle.count("\n") + 1) + 0.12
    if legend_handles:
        fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.025, 1 - (y - 0.04) / h),
                   ncol=ncol or len(legend_handles), frameon=False, fontsize=10, handletextpad=0.4, columnspacing=1.6)
        y += 0.32
    fig.text(0.03, 0.14 / h, SOURCE, ha="left", va="bottom", fontsize=8.5, color=MUTED)
    if axes_top:
        fig.subplots_adjust(top=1 - (y + 0.22) / h)
    return y


def clean(ax, grid="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=STONE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=300)
    fig.savefig(out / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)
    print(f"[figures] {out / stem}.png, .svg")


def x_(v):
    return f"{v:.1f}x"


# ------------------------------------------------------------------------------------------------------------- data
def compute(results: Path, followup: Path | None, data: Path):
    """Run-1 KL resamples exactly as checks.main (same rng order), plus follow-up @kvbf16 variants on the same resamples."""
    S = C.load_seq(results)
    extra = []
    if followup and followup.exists():
        F = C.load_seq(followup, run1_only=False)
        for name, df in F.items():
            ckpt, _, tag = name.partition("@")
            if tag == "kvbf16" and ckpt in C.REF_OF:
                S[name] = df
                C.REF_OF[name] = C.REF_OF[ckpt]
                extra.append(name)
    K = {}
    for b in C.REFS:   # resamples restarted per base model, as analyze.pooled (the public tables)
        w = C.own_weights(S, C.REFS[b], np.random.default_rng(C.SEED))
        K.update(C.kl_boot(S, C.VLLM_Q[b] + C.GGUF_Q[b] + [e for e in extra if e.startswith(b)], w))
    C.RESULTS.clear()
    log = results.parent / "qb.log"
    C.sec_levels(S, K)
    C.sec_did(K)
    C.sec_gguf(K, log if log.exists() else None)
    C.sec_tail(S, K, data)
    C.sec_accuracy()
    V = {name: val for name, val, *_ in C.RESULTS}
    return S, K, V, extra


def nonen(K, v):
    x = K[v][:, C.NON].mean(1) * 1000
    lo, hi = C.pct(x)
    return x[0], lo, hi


# ---------------------------------------------------------------------------------------------------------- figures
def fig_memory(K, V, extra, out, derived):
    """One KV condition per point: with the follow-up, every checkpoint on a 16-bit KV cache (the @kvbf16 rescoring for
    the three that declare FP8 KV); without it, the KV cache as served."""
    vllm4 = {"qwen38": ["qwen38-nvidia-nvfp4", "qwen38-unsloth-nvfp4", "qwen38-cyankiwi-awq"],
             "gemma4": ["gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4", "gemma4-cyankiwi-awq"]}
    shown = lambda v: f"{v}@kvbf16" if f"{v}@kvbf16" in extra else v
    ratios = [nonen(K, shown(o))[0] / nonen(K, f"{b}-unsloth-udq4kxl")[0] for b, os_ in vllm4.items() for o in os_]
    derived.update(gguf_vs_4bit_ratio_min=min(ratios), gguf_vs_4bit_ratio_max=max(ratios),
                   fig3_points={v: shown(v) for v in C.QUANT})
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.9), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.14, wspace=0.08)
    # direct labels only where the legend cannot tell points apart: one AWQ and one FP8 per panel need none; NVFP4
    # points are named by vendor, GGUF points by variant. (text, dx, dy points, ha); keyed by variant
    off = {"qwen38-radixark-nvfp4": ("RadixArk", 9, 4, "left"), "qwen38-nvidia-nvfp4": ("nvidia", 9, -4, "left"),
           "qwen38-unsloth-nvfp4": ("unsloth", 9, 0, "left"), "qwen38-unsloth-udq4km": ("UD-Q4_K_M", 9, 0, "left"),
           "qwen38-unsloth-udq4kxl": ("UD-Q4_K_XL", 9, 0, "left"),
           "gemma4-redhat-nvfp4": ("RedHatAI", 9, 0, "left"), "gemma4-nvidia-nvfp4": ("nvidia", 9, 0, "left"),
           "gemma4-unsloth-udq4kxl": ("UD-Q4_K_M and UD-Q4_K_XL", 10, -1, "left")}
    for ax, b in zip(axes, ["qwen38", "gemma4"]):
        for v in C.VLLM_Q[b] + C.GGUF_Q[b]:
            fam = LABEL[v][1]
            col, mk = FMT[fam]
            x = V[f"D.bpw.{v}"]
            y, lo, hi = nonen(K, shown(v))
            ax.plot([x, x], [lo, hi], color=col, lw=1.4, zorder=3, alpha=0.9)
            ax.plot(x, y, ls="none", marker=mk, ms=9, mfc=col if fam != "FP8" else PAPER, mec=col, mew=1.6, zorder=4)
            if v in off:
                txt, dx, dy, ha = off[v]
                ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=10,
                            color=INK)
        ax.set_yscale("log")
        ax.set_xlim(4.0, 9.3)
        ax.set_ylim(3, 300)
        ax.set_yticks([3, 10, 30, 100, 300])
        ax.set_yticklabels(["3", "10", "30", "100", "300"])
        ax.minorticks_off()
        ax.set_xlabel("bits per weight")
        ax.set_title(BASE_NAME[b], loc="left", fontsize=11.5, fontweight="bold", pad=8)
        clean(ax, grid="both")
    axes[0].set_ylabel("divergence from BF16 (mnat per token, log scale)")
    handles = [Line2D([], [], ls="none", marker=FMT[f][1], ms=8, mec=FMT[f][0], mew=1.5,
                      mfc=FMT[f][0] if f != "FP8" else PAPER, label=f) for f in ["GGUF Q4_K", "AWQ", "NVFP4", "FP8"]]
    kvnote = ("Every checkpoint on a 16-bit KV cache. " if extra else "KV cache as served. ")
    frame(fig, f"At similar size, Unsloth's UD-Q4_K_XL quants stay {x_(min(ratios))} to {x_(max(ratios))} closer to\n"
               f"full precision than NVFP4 and AWQ checkpoints",
          "KL divergence from BF16, mean over 29 non-English languages, with 95% intervals. " + kvnote +
          "NVFP4 also quantizes activations; GGUF and AWQ quantize weights only. vLLM 0.34 and llama.cpp, "
          "RTX PRO 6000 Blackwell.", handles)
    save(fig, out, "fig3_quant_divergence_vs_memory")


def fig_calibration(K, V, out):
    base_rows = [("Gemma 4: RedHatAI NVFP4 (English calibration)\nvs nvidia NVFP4 (cnn_dailymail + Nemotron-v2)",
                  "C.gemma_redhat_vs_nvidia.did"),
                 ("Qwen3.8: RadixArk NVFP4 (English calibration)\nvs nvidia NVFP4 (about 14% multilingual)",
                  "C.qwen_radixark_vs_nvidia.did"),
                 ("Qwen3.8: languages in nvidia's calibration data\n(de, es, fr, ja, zh) vs the other 24",
                  "C.qwen_calib_langs_did")]
    vals = {key: (V[key], V[key + "_lo"], V[key + "_hi"]) for _, key in base_rows}
    # follow-up: each test again with both sides on a BF16 KV cache, drawn under its as-served row
    idx = {l: i for i, l in enumerate(CODES)}
    cal = [idx[l] for l in ("de", "es", "fr", "ja", "zh")]
    oth = [i for l, i in idx.items() if l != "en" and i not in cal]

    def calib(a, b):
        r = K[a] / K[b]
        gm = lambda cols: np.exp(np.log(np.clip(r[:, cols], 1e-12, None)).mean(1))
        return gm(cal) / gm(oth)
    kv_rows = {"C.gemma_redhat_vs_nvidia.did": ("gemma4-redhat-nvfp4", "gemma4-nvidia-nvfp4@kvbf16",
                                                lambda a, b: C.geo_gap(K[a]) / C.geo_gap(K[b])),
               "C.qwen_radixark_vs_nvidia.did": ("qwen38-radixark-nvfp4@kvbf16", "qwen38-nvidia-nvfp4",
                                                 lambda a, b: C.geo_gap(K[a]) / C.geo_gap(K[b])),
               "C.qwen_calib_langs_did": ("qwen38-radixark-nvfp4@kvbf16", "qwen38-nvidia-nvfp4", calib)}
    rows, has_kv = [], False
    for lab, key in base_rows:
        rows.append((lab, key))
        a, b, f = kv_rows[key]
        if a in K and b in K:
            x = f(a, b)
            lo, hi = C.pct(x)
            k2 = key + "@kvbf16"
            rows.append(("same, both on a BF16 KV cache", k2))
            vals[k2] = (x[0], lo, hi)
            has_kv = True
    fig, ax = plt.subplots(figsize=(10, 3.6 + 0.65 * len(rows)))
    fig.subplots_adjust(left=0.44, right=0.95, bottom=0.95 / fig.get_figheight())
    for i, (lab, key) in enumerate(rows):
        p, lo, hi = vals[key]
        kvrow = key.endswith("@kvbf16")
        ax.plot([lo, hi], [i, i], color=ACCENT if kvrow else DEEP, lw=2.2, solid_capstyle="round", zorder=3)
        ax.plot(p, i, ls="none", marker="o", ms=9, mfc=PAPER if kvrow else DEEP, mec=ACCENT if kvrow else DEEP,
                mew=1.6 if kvrow else 1, zorder=4)
        ax.text(hi * 1.03, i, f"{p:.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="left", fontsize=9.5)
    ax.axvline(1, color=INK, lw=1, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 2)
    ticks = [0.5, 0.67, 1, 1.5, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0.5", "0.67", "1", "1.5", "2"])
    ax.minorticks_off()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=10, linespacing=1.3)
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.text(0.97, -0.62, "smaller non-English penalty", ha="right", va="center", fontsize=9,
            color=MUTED)
    ax.text(1.03, -0.62, "larger non-English penalty", ha="left", va="center", fontsize=9,
            color=MUTED)
    ax.set_xlabel("relative non-English penalty (log scale); 1 = no difference")
    clean(ax)
    frame(fig, "English-only calibration does not make the damage to other languages\nrelatively worse",
          "Difference in differences: how much more (above 1) or less (below 1) the first checkpoint's divergence "
          "grows outside English than the second's. Last test: nvidia's calibration languages against the rest. "
          + ("Open markers: the same test with both checkpoints on a BF16 KV cache instead of the FP8 cache vLLM "
             "selects by default for RadixArk's Qwen and nvidia's Gemma NVFP4 builds. " if has_kv else "")
          + "Point estimates and 95% paired, prompt-clustered intervals.")
    save(fig, out, "fig4_quant_calibration")


def tail_matrix(S, data):
    kind = {json.loads(l)["id"]: json.loads(l)["kind"] for l in (data / "chat_prompts.jsonl").open()}
    M = {}
    for v in C.QUANT:
        ref = S[C.REF_OF[v]]
        own = ref[ref.set == "own"].copy()
        own["kind"] = [kind[i.rsplit("#", 1)[0]] for i in own.index]
        own["d"] = own.slp - S[v].loc[own.index].slp
        a = own[own.kind == "instruct"].groupby("lang")[["d", "n"]].sum()
        kl = a.d / a.n
        M[v] = kl / np.median(kl[C.CORE])
    return pd.DataFrame(M).T[CODES]


def fig_tail(S, V, data, out, derived):
    M = tail_matrix(S, data)
    order_v = [v for b in ("qwen38", "gemma4") for v in C.VLLM_Q[b] + C.GGUF_Q[b]]
    M = M.loc[order_v]
    core, added = CODES[:20], CODES[20:]
    srt = lambda cols: sorted(cols, key=lambda c: -np.log(M[c]).mean())
    cols = srt(core) + srt(added)
    M = M[cols]
    zu = [V[f"E.instruct_zu_over_core.{v}"] for v in C.QUANT]
    is_ = [V[f"E.instruct_is_over_core.{v}"] for v in C.QUANT]
    derived.update(zu_over_core_min=min(zu), zu_over_core_max=max(zu), is_over_core_min=min(is_),
                   is_over_core_max=max(is_))
    cmap = LinearSegmentedColormap.from_list("div", [DEEP, "#8FA3CF", "#F1EEE6", "#D9B27C", "#8A4F0C"])
    fig, ax = plt.subplots(figsize=(12, 7.6))
    fig.subplots_adjust(left=0.2, right=0.9, bottom=0.17)
    xs = [i + (0.5 if i >= 20 else 0) for i in range(len(cols))]
    ys = [i + (0.5 if i >= 7 else 0) for i in range(len(order_v))]
    norm = LogNorm(vmin=1 / 3, vmax=3)
    for yi, v in zip(ys, order_v):
        for xi, c in zip(xs, cols):
            val = M.loc[v, c]
            ax.add_patch(plt.Rectangle((xi - 0.47, yi - 0.47), 0.94, 0.94, color=cmap(norm(np.clip(val, 1 / 3, 3))),
                                       lw=0))
            if c in ("zu", "is"):
                ax.text(xi, yi, f"{val:.1f}", ha="center", va="center", fontsize=8,
                        color=PAPER if val > 2.2 else INK)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylim(ys[-1] + 0.6, -0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([INFO[c]["name"] for c in cols], rotation=60, ha="right", rotation_mode="anchor", fontsize=9.5)
    for t, c in zip(ax.get_xticklabels(), cols):
        if c in ("zu", "is"):
            t.set_fontweight("bold"); t.set_color(INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{'Qwen3.8' if v.startswith('qwen') else 'Gemma 4'}  "
                        f"{LABEL[v][0].replace('Qwen FP8 (official)', 'official FP8')}" for v in order_v], fontsize=9.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.text(9.5, -1.0, "major languages (same prompts as English)", ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.text(xs[20] + 4.5, -1.0, "added languages", ha="center", va="bottom", fontsize=9, color=MUTED)
    cax = fig.add_axes([0.925, 0.25, 0.012, 0.4])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_ticks([1 / 3, 0.5, 1, 2, 3])
    cb.set_ticklabels(["0.33x", "0.5x", "1x", "2x", "3x"])
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=0, labelsize=9, colors=MUTED)
    cax.set_title("vs median\nmajor language", fontsize=8.5, color=MUTED, loc="left", pad=6)
    frame(fig, f"Zulu and Icelandic are the consistent tail: {min(zu):.1f}x to {max(is_):.1f}x the divergence of the\n"
               f"major languages, in every quantized checkpoint",
          "Per-language KL divergence from BF16 divided by the median of the 19 major non-English languages, "
          "same checkpoint, KV cache as served. Instruction prompts only (5 per major language, 15 per added language), so every "
          "language sees the same kind of prompt. Rows: 13 quantized checkpoints; columns sorted by mean ratio "
          "within each group.", axes_top=False)
    fig.subplots_adjust(top=1 - 2.0 / 7.6)
    save(fig, out, "fig5_quant_language_tail")


def fig_flips(V, out):
    rows = []
    for rep in ["qwen38", "qwen38_gguf", "gemma4", "gemma4_gguf"]:
        pl = C.legacy_summary(rep)["per_language"]
        for v, langs in pl.items():
            if v not in C.QUANT:
                continue
            for lang, r in langs.items():
                if "d_gmmlu_lite" in r:
                    d, lo, hi = r["d_gmmlu_lite"]
                    rows.append(dict(v=v, kl=r["kl_own"][0] * 1000, d=d, hi=hi, flip=r["flip_gmmlu_lite"]))
    A = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, wspace=0.22)
    sig = A.hi < 0
    for ax, col, ylab, key in ((axes[0], "d", "accuracy change vs BF16 (points)", "F.spearman_kl_dacc.gmmlu_lite"),
                               (axes[1], "flip", "answers that changed (% of items)", "F.spearman_kl_flip.gmmlu_lite")):
        ax.plot(A.kl[~sig], A[col][~sig], ls="none", marker="o", ms=5.5, mfc=ACCENT, mec=PAPER, mew=0.5, alpha=0.85)
        ax.plot(A.kl[sig], A[col][sig], ls="none", marker="o", ms=6, mfc=OCHRE, mec=PAPER, mew=0.5)
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 400])
        ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "400"])
        ax.minorticks_off()
        ax.set_xlabel("divergence from BF16 in that language (mnat per token, log)")
        ax.set_title(f"{ylab}\nSpearman {V[key]:.2f}".replace("-", "−"), loc="left", fontsize=10.5, pad=8)
        clean(ax, grid="both")
    axes[0].axhline(0, color=INK, lw=0.9, zorder=1)
    handles = [Line2D([], [], ls="none", marker="o", ms=6.5, mfc=ACCENT, mec=PAPER, label="checkpoint × language"),
               Line2D([], [], ls="none", marker="o", ms=6.5, mfc=OCHRE, mec=PAPER,
                      label="accuracy drop significant at 95%")]
    y = frame(fig, "Per-language accuracy barely tracks divergence; the share of changed answers does",
          f"Global-MMLU-Lite, 13 quantized checkpoints × 13 languages ({len(A)} cells, 400 items each). Across "
          f"all four benchmarks, {V['F.sig_drops']} of {V['F.cells']:,} cells show a significant accuracy drop; "
          f"identical weights in a different engine already give {V['F.control_sig_drops']} of "
          f"{V['F.control_cells']}.", handles, axes_top=False)
    fig.subplots_adjust(top=1 - (y + 0.5) / fig.get_figheight())
    save(fig, out, "fig6_quant_accuracy_vs_flips")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=HERE / "results_raw")
    ap.add_argument("--followup", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    S, K, V, extra = compute(a.results, a.followup, a.data)
    rel = lambda p: str(p.resolve().relative_to(REPO)) if p.resolve().is_relative_to(REPO) else str(p)
    derived = {"results": rel(a.results), "followup_variants": extra}
    for v in C.QUANT + extra:
        y, lo, hi = nonen(K, v)
        derived[f"kl_nonen_x1000.{v}"] = [y, lo, hi]
    fig_memory(K, V, extra, a.out, derived)
    fig_calibration(K, V, a.out)
    fig_tail(S, V, a.data, a.out, derived)
    fig_flips(V, a.out)
    (a.out / "derived_quantbench.json").write_text(json.dumps(derived, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
