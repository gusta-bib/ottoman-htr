# Figure 1 of the manuscript: workflow of the line-level pipeline (matplotlib).
# Writes Figure_1.png (600 dpi), Figure_1.pdf and Figure_1.svg next to this script.
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = "DejaVu Sans"
C = {"src": "#F8CFCF", "prep": "#CFE2F6", "model": "#FFF6C2", "eval": "#CFF0CF"}
fig, ax = plt.subplots(figsize=(7.6, 8.4))
ax.set_xlim(0, 132); ax.set_ylim(2, 110); ax.axis("off")
B = {}


def box(k, x, y, text, kind, w=26, h=6.4):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=1.6",
                                fc=C[kind], ec="black", lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=7.5, linespacing=1.25)
    B[k] = (x, y, w, h)


def line(pts):
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color="black", lw=0.9)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black", mutation_scale=9))


top = lambda k: (B[k][0], B[k][1] + B[k][3] / 2 + 0.7)
bot = lambda k: (B[k][0], B[k][1] - B[k][3] / 2 - 0.4)

box("riqa", 18, 104, "Curated Riqa lines\n(Osmanlica.com)", "src")
box("yok", 52, 104, "YÖK thesis pages\nand transliterations", "src", w=28)
box("base", 92, 104, "Base model\n(sherif1313, tied)", "model", w=24)
box("rt", 39, 89, "Reverse transliteration\n(Gemini)", "prep", w=31)
box("seg", 70, 89, "Line segmentation\n(AHDoc)", "prep", w=27)
box("a1", 18, 74, "Azra 1", "model", w=20)
box("draft", 70, 74, "Draft transcription\nby Azra 1", "prep", w=27)
box("align", 70, 60, "Alignment with page text\n(similarity ≥ 0.60)", "prep", w=32)
box("boot", 70, 48, "Bootstrapped line pairs", "prep", w=32)
box("reg", 44, 33, "Azra 2-matched, Azra 2-scaled,\nContinued and Joint training", "model", w=50)
box("crnn", 91, 33, "CRNN+CTC\ncontrols", "model", w=18)
box("bench", 47, 19, "Riqa-157, MAKHZAN-142 and Osman Ağa-201", "eval", w=62, h=5.4)
box("met", 27, 7, "Corpus CER, WER, chrF++\n(raw and normalized)", "eval", w=35)
box("stat", 68, 7, "Cluster-bootstrap tests\nand error analysis", "eval", w=35)

line([bot("yok"), (52, 97), (39, 97), top("rt")])
line([bot("yok"), (52, 97), (70, 97), top("seg")])
line([bot("riqa"), top("a1")])
line([bot("rt"), (39, 81.5), (18, 81.5), (18, 77.9)])
line([bot("seg"), top("draft")])
line([(28.3, 74), (56.2, 74)])
line([bot("draft"), top("align")])
line([bot("align"), top("boot")])
line([bot("a1"), (18, 36.9)])
line([bot("boot"), (70, 36.9)])
line([bot("boot"), (70, 40.5), (91, 40.5), top("crnn")])
line([bot("base"), (92, 43), (58, 43), (58, 36.9)])
line([bot("reg"), (44, 22.4)])
line([bot("crnn"), (91, 25.5), (66, 25.5), (66, 22.4)])
line([bot("bench"), (47, 12.5), (27, 12.5), top("met")])
line([bot("bench"), (47, 12.5), (68, 12.5), top("stat")])
for y, t in [(104, "1. Data sources"), (81, "2. Data preparation"), (33, "3. Model training"), (13, "4. Evaluation")]:
    ax.text(131, y, t, ha="right", va="center", fontsize=8.4, weight="bold")
H = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(H, "Figure_1.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(H, "Figure_1.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(H, "Figure_1.svg"), bbox_inches="tight")
print("ok")
