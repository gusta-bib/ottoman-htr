#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 1 - data flow and data lineage of the study, drawn programmatically with
matplotlib (no generative-AI tool).  Every count is read from
evaluation_results/summary/number_registry.json; training settings come from the
same registry (training_logs/training_configurations.json).
Outputs editable SVG, PDF and 600-dpi PNG.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "figures")
REG = json.load(open(os.path.join(REPO, "evaluation_results", "summary", "number_registry.json"), encoding="utf-8"))


def d(k):
    return REG[k]["display"]


INK, MUTED, EDGE, FILL, ACC = "#1f1f1e", "#5f5e5a", "#8a8984", "#ffffff", "#2a78d6"


def box(ax, x, y, w, h, title, lines, fill=FILL, edge=EDGE, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=fill, ec=edge, lw=lw, zorder=2))
    ax.text(x + 0.9, y + h - 0.9, title, ha="left", va="top", fontsize=7.6, fontweight="bold", color=INK, zorder=3)
    ax.text(x + 0.9, y + h - 3.4, "\n".join(lines), ha="left", va="top", fontsize=6.7, color=INK, linespacing=1.35, zorder=3)


def arrow(ax, x1, y1, x2, y2, label=None, lx=None, ly=None, dashed=False, color=MUTED, ha="center"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, ls="--" if dashed else "-",
                                shrinkA=0, shrinkB=0, mutation_scale=9))
    if label:
        ax.text(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2, label,
                fontsize=6.3, color=INK, ha=ha, va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))


def poly(ax, pts, dashed=False, color=MUTED, label=None, lx=None, ly=None):
    """Orthogonal connector: straight segments through pts, arrow head on the last one."""
    xs, ys = zip(*pts[:-1])
    ax.plot(list(xs) + [pts[-2][0]], list(ys) + [pts[-2][1]], color=color, lw=1.0, ls="--" if dashed else "-", zorder=1)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], dashed=dashed, color=color)
    if label:
        ax.text(lx, ly, label, fontsize=6.3, color=INK, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(9.6, 8.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(-2.5, 92)
    ax.axis("off")
    for y0, h, lab in ((62, 29, "1  Curated sources and seed model"), (33, 26, "2  Automated line-pair generation"),
                       (-1.5, 31.5, "3  Training regimes and evaluation")):
        ax.add_patch(FancyBboxPatch((0.5, y0), 99, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc="#f4f3ef", ec="none", zorder=0))
        ax.text(98.6, y0 + h - 0.8, lab, fontsize=7.4, fontweight="bold", color=MUTED, va="top", ha="right")

    # ---------------- stage 1
    box(ax, 2, 64, 30, 18.5, "Osmanlica.com Riqa lines", [
        f"{d('prov.riqa.all_curated_lines')} expert line transcriptions",
        f"train: {d('prov.riqa.train_lines')} lines ({d('prov.riqa.train_doc_images')} document images)",
        f"test: Riqa-157 = {d('prov.riqa.test_lines')} lines ({d('prov.riqa.test_doc_images')} images,",
        f"  all {d('prov.riqa.test_doc_images_shared_with_train')} also in train: line-level split)",
        f"Riqa-112: {d('riqa112.n_lines')} lines with non-empty",
        "  commercial output (conditional)"])
    box(ax, 35, 64, 30, 18.5, "YÖK thesis pages (court registers)", [
        "page images + academic Latin",
        "  transliterations (18 theses)",
        "Gemini reverse-transliteration",
        "  to Arabic script (Appendix A)",
        f"Azra 1 page split: {d('prov.yok.azra1_pages.train')} / {d('prov.yok.azra1_pages.val')} / {d('prov.yok.azra1_pages.test')}",
        "  (train / val / test pages)"])
    box(ax, 68, 64, 30, 18.5, "Azra 1 (curated regime)", [
        "base: sherif1313 (Qwen2.5-VL-3B),",
        "  embedding weights tied",
        f"data: {d('prov.riqa.train_lines')} lines + {d('prov.yok.azra1_pages.train')} pages",
        f"LoRA r = 16, LR {d('train.azra1.lr')}, effective batch 16",
        f"{d('train.azra1.epochs')} epochs, {d('train.azra1.steps')} steps"], edge=ACC, lw=1.2)
    poly(ax, [(17, 83.1), (17, 86.0), (83, 86.0), (83, 83.1)], label=f"{d('prov.riqa.train_lines')} curated lines", lx=50, ly=86.0)
    arrow(ax, 65.2, 75, 67.8, 75)

    # ---------------- stage 2
    box(ax, 2, 35, 30, 19, "1. Line segmentation (AHDoc)", [
        "off-the-shelf DBNet detector",
        f"20-page audit (IoU ≥ 0.5):",
        f"  precision {d('seg.precision')}, recall {d('seg.recall')}",
        "crops sorted top-to-bottom"])
    box(ax, 35, 35, 30, 19, "2. Draft + monotonic alignment", [
        "Azra 1 transcribes each crop",
        "difflib similarity to the page's",
        "  reverse-transliterated text",
        "keep pairs with ratio ≥ 0.60",
        "(self-distillation dependency)"])
    box(ax, 68, 35, 30, 19, "3. Retained bootstrapped pairs", [
        f"{d('pipe.retained_pairs')} pairs from {d('pipe.pages')} pages,",
        f"  {d('pipe.theses')} theses",
        f"split: {d('prov.yok.bootstrap_lines.train')} / {d('prov.yok.bootstrap_lines.val')} / {d('prov.yok.bootstrap_lines.test')} lines",
        f"{d('prov.yok.azra1_train_pages_reused_in_bootstrap_train')} of {d('prov.yok.azra1_pages.train')} Azra 1 train",
        "  pages reused in bootstrap train",
        f"300-pair audit: {d('audit.ge75_pct')} scored ≥ 75"])
    poly(ax, [(42, 63.7), (42, 60.6), (17, 60.6), (17, 54.3)], label="page images", lx=29, ly=60.6)
    arrow(ax, 50, 63.7, 50, 54.3, "page text", 50, 57.0)
    poly(ax, [(83, 63.7), (83, 60.6), (57, 60.6), (57, 54.3)], dashed=True, color=ACC, label="line drafts", lx=70, ly=60.6)
    arrow(ax, 32.2, 44.5, 34.8, 44.5)
    arrow(ax, 65.2, 44.5, 67.8, 44.5)

    # ---------------- stage 3
    box(ax, 2, 0.5, 30, 25.0, "Transfer regimes (sherif1313+LoRA)", [
        f"Azra 2-matched: {d('prov.yok.bootstrap_lines.train')} bootstrapped",
        "  lines, r = 16, LR 1e-5, 3 epochs",
        f"Azra 2-scaled: same lines, r = 32,",
        f"  LR {d('train.azra2_scaled.lr')}, early stop at {d('train.azra2_scaled.steps')}",
        f"Azra 1 → Continued: Azra 1 adapter,",
        f"  bootstrapped lines, LR {d('train.azra1_continued.lr')}, 1 epoch",
        f"Azra Joint: new adapter, {d('data.joint_total_lines')}",
        f"  lines, LR {d('train.azra_joint.lr')}, 1 epoch"], edge=ACC, lw=1.2)
    box(ax, 35, 0.5, 30, 25.0, "No-transfer control (CRNN+CTC)", [
        f"{d('train.crnn_curated.params')} parameters, random init.",
        f"Curated: {d('prov.riqa.train_lines')} lines,",
        f"  {d('train.crnn_curated.epochs')} epochs, batch {d('train.crnn_curated.batch')}",
        f"Joint: {d('data.joint_total_lines')} lines,",
        f"  {d('train.crnn_joint.epochs')} epochs, batch {d('train.crnn_joint.batch')}",
        "isolates the Arabic pre-training",
        "  effect; repeats the bootstrap",
        "  effect in a second architecture"])
    box(ax, 68, 0.5, 30, 25.0, "Evaluation (pre-cropped lines)", [
        f"Riqa-157: {d('riqa157.n_lines')} lines, {d('riqa157.n_clusters')} images",
        f"Riqa-112: conditional subset",
        f"MAKHZAN-142: {d('makhzan142.n_lines')} lines, {d('makhzan142.n_clusters')} pages,",
        f"  {d('makhzan142.n_manuscripts')} manuscripts (cross-style)",
        "corpus CER / WER / chrF++,",
        "  raw and normalised",
        f"cluster bootstrap B = {d('stats.B')},",
        "  Holm within benchmark × metric"])
    poly(ax, [(83, 34.7), (83, 31.6), (17, 31.6), (17, 25.8)], label=f"bootstrapped lines (plus the {d('prov.riqa.train_lines')} curated lines for Azra Joint and CRNN+CTC Joint)", lx=50, ly=31.6)
    arrow(ax, 50, 31.6, 50, 25.8)
    arrow(ax, 65.2, 13, 67.8, 13)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"Figure_1_Pipeline_DataFlow.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
    print("Figure 1 written to", OUT)


if __name__ == "__main__":
    main()
