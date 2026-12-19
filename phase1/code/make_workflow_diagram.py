import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

steps = [
    "Public wrist data\nMHEALTH (acc+gyro)\nWHARF (acc only)",
    "Windowing\n(256 / 128 samples,\n50% overlap,\none label per window)",
    "Feature extraction\n(20 types per axis\n+ SMA -> 122 / 61\nfeatures)",
    "Feature selection\n(LR-RFE /\nSFM-RidgeCV)\nsweep of N features",
    "Random Forest\n(A: random 70/30 x5\nB: subject-wise\n5-fold GroupKFold)",
    "Accuracy, macro-F1\n& energy per split\n(Table 1 cost model)",
    "Pareto front +\nknee-point\nbest trade-off",
]

fig, ax = plt.subplots(figsize=(13, 3.2))
ax.set_xlim(0, len(steps))
ax.set_ylim(0, 1)
ax.axis("off")

box_w, box_h = 0.86, 0.6
for i, text in enumerate(steps):
    x = i + 0.5
    box = FancyBboxPatch((x - box_w / 2, 0.5 - box_h / 2), box_w, box_h,
                          boxstyle="round,pad=0.02,rounding_size=0.04",
                          linewidth=1.3, edgecolor="#2b6cb0", facecolor="#ebf8ff")
    ax.add_patch(box)
    ax.text(x, 0.5, text, ha="center", va="center", fontsize=8.3)
    if i < len(steps) - 1:
        arrow = FancyArrowPatch((x + box_w / 2, 0.5), (x + 1 - box_w / 2, 0.5),
                                 arrowstyle="-|>", mutation_scale=14, color="#2b6cb0", linewidth=1.3)
        ax.add_patch(arrow)

fig.tight_layout()
out_path = os.path.join(FIG_DIR, "fig0_workflow_diagram.png")
fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.08)
print(f"Saved {out_path}")
