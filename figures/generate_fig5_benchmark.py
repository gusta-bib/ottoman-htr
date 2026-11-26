#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 5 - corpus CER (raw and normalised) with 95% cluster-bootstrap CIs on
Riqa-157 (primary) and MAKHZAN-142 (cross-style).  Every value is read from
evaluation_results/summary/number_registry.json (master_evaluation_suite.py).
Outputs editable SVG (text kept as text), PDF (Type 42 fonts) and 600-dpi PNG.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "figures")
REG = json.load(open(os.path.join(REPO, "evaluation_results", "summary", "number_registry.json"), encoding="utf-8"))

GROUPS = [
    ("Cross-lingual transfer (sherif1313 + LoRA)", [
        ("azra1", "Azra 1 (curated)"),
        ("azra2_matched", "Azra 2-matched (bootstrapped)"),
        ("azra2_scaled", "Azra 2-scaled (bootstrapped)"),
        ("azra1_continued", "Azra 1 → Continued"),
        ("azra_joint", "Azra Joint (curated + bootstrapped)"),
    ]),
    ("No-transfer control (trained from scratch)", [
        ("crnn_curated", "CRNN+CTC (Curated)"),
        ("crnn_joint", "CRNN+CTC (Joint)"),
    ]),
    ("References", [
        ("base_tied", "Base Model (zero-shot, tied)"),
        ("osmanlica", "Osmanlica.com (commercial)"),
        ("trocr_zs", "TrOCR-Arabic (zero-shot)"),
    ]),
]
RAW_C, NORM_C = "#2a78d6", "#eb6834"   # validated categorical slots 1-2 (dataviz palette)
INK, MUTED, GRID = "#1f1f1e", "#5f5e5a", "#d9d8d3"


def v(b, s, m):
    return 100 * REG[f"{b}.{s}.{m}"]["value"], [100 * x for x in REG[f"{b}.{s}.{m}_ci95"]["value"]]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.edgecolor": MUTED, "axes.linewidth": 0.6})
    rows, labels, heads = [], [], []
    y = 0.0
    for gname, items in GROUPS:
        heads.append((y, gname))
        y += 1.0
        for k, lab in items:
            rows.append((y, k))
            labels.append((y, lab))
            y += 1.0
        y += 0.35
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.3), sharey=True)
    for ax, (b, title) in zip(axes, (("riqa157", "(a) Riqa-157 (primary)"),
                                     ("makhzan142", "(b) MAKHZAN-142 (cross-style)"))):
        for yy, k in rows:
            for m, c, mk, off, fc in (("cer_raw", RAW_C, "o", -0.17, RAW_C), ("cer_norm", NORM_C, "s", 0.17, "white")):
                p, (lo, hi) = v(b, k, m)
                ax.plot([lo, hi], [yy + off] * 2, color=c, lw=1.2, solid_capstyle="round", zorder=2)
                ax.plot(p, yy + off, marker=mk, ms=4.6, mfc=fc, mec=c, mew=1.2, ls="none", zorder=3)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=MUTED, labelsize=7.5)
        ax.set_xlabel("Corpus CER (%)", color=INK, fontsize=8)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        for yy, g in heads:
            ax.axhline(yy + 0.5, color=GRID, lw=0.5)
    axes[0].set_yticks([yy for yy, _ in labels] + [yy for yy, _ in heads])
    axes[0].set_yticklabels([lab for _, lab in labels] + [g for _, g in heads], fontsize=7.5, color=INK)
    for t, (yy, _) in zip(axes[0].get_yticklabels()[len(labels):], heads):
        t.set_fontweight("bold")
        t.set_color(MUTED)
    axes[0].set_ylim(y - 0.6, -0.6)
    h1 = plt.Line2D([], [], color=RAW_C, marker="o", mfc=RAW_C, ms=4.6, lw=1.2, label="Raw corpus CER (95% CI)")
    h2 = plt.Line2D([], [], color=NORM_C, marker="s", mfc="white", mec=NORM_C, ms=4.6, lw=1.2, label="Normalised corpus CER (95% CI)")
    fig.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.6, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.0)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"Figure_5_Benchmark_Comparison.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
    print("Figure 5 written to", OUT)


if __name__ == "__main__":
    main()
