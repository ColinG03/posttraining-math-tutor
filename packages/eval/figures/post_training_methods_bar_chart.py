import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

methods = [
    "Qwen3-235B Teacher",
    "SFT → On-policy",
    "Off-policy → On-policy",
    "On-policy Only",
    "SFT → Off-policy\n→ On-policy",
    "Off-policy Only",
    "Base Qwen3-4B",
    "SFT → Off-policy",
    "SFT Only",
]

overall_scores = [7.45, 6.43, 6.41, 6.32, 6.16, 5.86, 5.76, 5.66, 5.06]

is_teacher = [True,  False, False, False, False, False, False, False, False]
is_base =    [False, False, False, False, False, False, True,  False, False]

BLUE_TRAINED = "#3B82F6"
GOLD_TEACHER = "#F59E0B"
SLATE_BASE = "#64748B"

colors = []
for i in range(len(methods)):
    if is_teacher[i]:
        colors.append(GOLD_TEACHER)
    elif is_base[i]:
        colors.append(SLATE_BASE)
    else:
        colors.append(BLUE_TRAINED)

edge_colors = []
for i in range(len(methods)):
    if is_teacher[i]:
        edge_colors.append("#D97706")
    else:
        edge_colors.append("none")

fig, ax = plt.subplots(figsize=(10, 5))

y_pos = np.arange(len(methods))[::-1]

bars = ax.barh(
    y_pos,
    overall_scores,
    height=0.65,
    color=colors,
    edgecolor=edge_colors,
    linewidth=[2 if is_teacher[i] else 0 for i in range(len(methods))],
    zorder=3,
)

for i, bar in enumerate(bars):
    if is_teacher[i]:
        bar.set_hatch("//")
        bar.set_alpha(0.85)

for i, score in enumerate(overall_scores):
    ax.text(
        score + 0.06,
        y_pos[i],
        f"{score:.2f}",
        va="center",
        ha="left",
        fontsize=10,
        fontweight="bold",
        color="#1E293B",
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(methods, fontsize=10)
ax.set_xlabel("Overall Tutoring Score (LLM Judge, 0–10)", fontsize=11, labelpad=8)
ax.set_xlim(0, 8.3)

ax.axvline(x=5.76, color=SLATE_BASE, linestyle="--", linewidth=1.2, alpha=0.6, zorder=1)
ax.annotate(
    "Base Qwen3-4B",
    xy=(5.76, y_pos[0] + 0.45),
    fontsize=9,
    fontweight="bold",
    color=SLATE_BASE,
    ha="center",
    va="bottom",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=SLATE_BASE,
              alpha=0.8, linewidth=0.8),
)

legend_elements = [
    mpatches.Patch(facecolor=GOLD_TEACHER, edgecolor="#D97706", linewidth=1.5,
                   hatch="//", alpha=0.85, label="Teacher (Qwen3-235B)"),
    mpatches.Patch(facecolor=BLUE_TRAINED, label="Trained"),
    mpatches.Patch(facecolor=SLATE_BASE, label="Base Qwen3-4B"),
]
ax.legend(
    handles=legend_elements,
    loc="lower right",
    fontsize=9,
    framealpha=0.9,
    edgecolor="#CBD5E1",
)

ax.xaxis.grid(True, alpha=0.3, linestyle="-", zorder=0)
ax.set_axisbelow(True)

plt.tight_layout()
out_dir = os.path.dirname(os.path.abspath(__file__))
plt.savefig(
    os.path.join(out_dir, "post_training_methods_bar_chart.png"),
    bbox_inches="tight",
    facecolor="white",
)
print(f"Saved to {out_dir}/")
