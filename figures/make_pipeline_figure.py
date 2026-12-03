"""Draw the pipeline overview of the report.
The numbers in the boxes are the outputs of notebooks 01 to 04.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "pipeline.pdf"

fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")


def box(x, y, w, h, text, color="#f2f2f2", edge="#555555", bold_first=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                facecolor=color, edgecolor=edge, linewidth=0.8))
    first, *rest = text.split("\n")
    if rest:
        ax.text(x, y + 0.33, first, ha="center", va="center", fontsize=7, fontweight="bold" if bold_first else None)
        ax.text(x, y - 0.38, "\n".join(rest), ha="center", va="center", fontsize=6.3)
    else:
        ax.text(x, y, first, ha="center", va="center", fontsize=7, fontweight="bold" if bold_first else None)


def arrow(x0, y0, x1, y1, label=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.9, shrinkA=0, shrinkB=0))
    if label:
        ax.text(x0 + 0.15, (y0 + y1) / 2, label, ha="left", va="center", fontsize=6.3, style="italic")


# Questions
box(5, 9.2, 9.6, 1.1, "537,174 questions (normalised, deduplicated)")
# Two candidate generators
box(2.45, 6.6, 4.7, 1.7, "MinHash-LSH (own)\nword sets, $k=96$, $(b,r)=(16,6)$", color="#dbe9f6", edge="#0072B2")
box(7.55, 6.6, 4.7, 1.7, "Embeddings + HNSW (new)\nMiniLM, $K=50$, cosine $\\geq 0.70$", color="#fbe3d6", edge="#D55E00")
arrow(2.45, 8.65, 2.45, 7.45)
arrow(7.55, 8.65, 7.55, 7.45)
# Graph
box(5, 3.75, 9.6, 1.5, "Candidate graph\nedges: Jaccard $\\geq 0.9$ or cosine $\\geq 0.75$")
arrow(2.45, 5.75, 2.45, 4.5, "26.9M pairs")
arrow(7.55, 5.75, 7.55, 4.5, "2.31M pairs")
# Clustering
box(5, 1.0, 9.6, 1.5, "Louvain clustering ($\\gamma=20$)\ngroups of duplicate questions")
arrow(5, 3.0, 5, 1.75)

fig.tight_layout(pad=0.1)
fig.savefig(OUT, metadata={"CreationDate": None})
print("saved", OUT)
