import os
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "figure.dpi": 200,
})

METRICS = [
    "Solution\nWithholding",
    "Math\nSoundness",
    "Diagnostic\nAccuracy",
    "Socratic\nDepth",
    "Tone",
]
N_METRICS = len(METRICS)

# ── Chart 1 data: on-policy trajectory from off-policy final (Table 1) ──
#                              SW     MS     DA     SD    Tone
TRAJECTORY = {
    "Step 0 (off-policy final)": [7.79, 8.13, 3.78, 4.34, 5.28],
    "Step 8":                     [7.20, 7.47, 5.14, 5.82, 7.16],
    "Step 44":                    [7.65, 8.27, 4.21, 4.64, 5.67],
    "Step 250 (final)":           [6.47, 6.75, 5.33, 5.95, 7.53],
}
TRAJECTORY_COLORS = {
    "Step 0 (off-policy final)": "#94A3B8",
    "Step 8":                     "#10B981",
    "Step 44":                    "#EF4444",
    "Step 250 (final)":           "#3B82F6",
}
TRAJECTORY_STYLES = {
    "Step 0 (off-policy final)": (0, (4, 3)),
    "Step 8":                     "-",
    "Step 44":                    "-",
    "Step 250 (final)":           "-",
}
TRAJECTORY_ZORDER = {
    "Step 0 (off-policy final)": 2,
    "Step 8":                     4,
    "Step 44":                    3,
    "Step 250 (final)":           3,
}

# ── Chart 2 data: pipeline comparison at on-policy step 44 (Table 2) ──
#                                         SW     MS     DA     SD    Tone
PIPELINES = {
    "Off-policy final → step 44":     [7.65, 8.27, 4.21, 4.64, 5.67],
    "Off-policy step 20 → step 44":   [7.44, 8.13, 5.19, 5.48, 6.86],
}
PIPELINE_COLORS = {
    "Off-policy final → step 44":     "#EF4444",
    "Off-policy step 20 → step 44":   "#10B981",
}

SCALE_MIN = 3.0
SCALE_MAX = 9.0
GRID_TICKS = [4, 5, 6, 7, 8]


def draw_radar(ax, data, colors, styles=None, zorders=None):
    angles = np.linspace(0, 2 * np.pi, N_METRICS, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_rlim(SCALE_MIN, SCALE_MAX)
    ax.set_rticks(GRID_TICKS)
    ax.set_yticklabels([str(v) for v in GRID_TICKS], fontsize=8, color="#64748B")
    ax.yaxis.set_tick_params(labelsize=8)

    ax.set_xticks(angles)
    ax.set_xticklabels(METRICS, fontsize=10, fontweight="bold", color="#1E293B")
    ax.tick_params(axis="x", pad=18)

    ax.spines["polar"].set_color("#CBD5E1")
    ax.spines["polar"].set_linewidth(0.8)
    ax.grid(color="#E2E8F0", linewidth=0.6)

    for label, values in data.items():
        vals = values + values[:1]
        color = colors[label]
        ls = styles[label] if styles else "-"
        zo = zorders[label] if zorders else 3
        ax.plot(angles_closed, vals, color=color, linewidth=2.4, linestyle=ls,
                label=label, zorder=zo)
        ax.fill(angles_closed, vals, color=color, alpha=0.10, zorder=zo - 1)
        ax.scatter(angles, values, color=color, s=32, zorder=zo + 1,
                   edgecolors="white", linewidths=0.7)


def save(fig, name, out_dir):
    fig.savefig(os.path.join(out_dir, f"{name}.png"),
                bbox_inches="tight", facecolor="white")


out_dir = os.path.dirname(os.path.abspath(__file__))

# ── Figure 1: surge-crash-recover trajectory ──
fig1, ax1 = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection="polar"))
draw_radar(ax1, TRAJECTORY, TRAJECTORY_COLORS, TRAJECTORY_STYLES, TRAJECTORY_ZORDER)
ax1.legend(
    loc="upper left",
    bbox_to_anchor=(-0.15, 1.08),
    fontsize=9,
    framealpha=0.95,
    edgecolor="#CBD5E1",
    handlelength=2.0,
)
fig1.tight_layout()
save(fig1, "surge_crash_recover_radar", out_dir)

# ── Figure 2: pipeline comparison at step 44 ──
fig2, ax2 = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection="polar"))
draw_radar(ax2, PIPELINES, PIPELINE_COLORS)
ax2.legend(
    loc="upper left",
    bbox_to_anchor=(-0.15, 1.08),
    fontsize=9,
    framealpha=0.95,
    edgecolor="#CBD5E1",
    handlelength=2.0,
)
fig2.tight_layout()
save(fig2, "pipeline_comparison_radar", out_dir)

# ── Figure 3: final model comparison (both pipelines run to completion) ──
#                                                   SW     MS     DA     SD    Tone
FINALS = {
    "Off-policy final → on-policy final (6.41)": [6.47, 6.75, 5.33, 5.95, 7.53],
    "Off-policy step 20 → on-policy step 44 (6.62)": [7.44, 8.13, 5.19, 5.48, 6.86],
}
FINALS_COLORS = {
    "Off-policy final → on-policy final (6.41)": "#3B82F6",
    "Off-policy step 20 → on-policy step 44 (6.62)": "#10B981",
}

fig3, ax3 = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection="polar"))
draw_radar(ax3, FINALS, FINALS_COLORS)
ax3.legend(
    loc="lower left",
    bbox_to_anchor=(-0.18, -0.12),
    fontsize=9,
    framealpha=0.95,
    edgecolor="#CBD5E1",
    handlelength=2.0,
)
fig3.tight_layout()
save(fig3, "final_model_comparison_radar", out_dir)

# ── Figure 4: three-way comparison (step 8, final, optimized) ──
#                                                          SW     MS     DA     SD    Tone
THREE_WAY = {
    "Off-policy final → on-policy step 8 (6.56)":        [7.20, 7.47, 5.14, 5.82, 7.16],
    "Off-policy final → on-policy final (6.41)":          [6.47, 6.75, 5.33, 5.95, 7.53],
    "Off-policy step 20 → on-policy step 44 (6.62)":     [7.44, 8.13, 5.19, 5.48, 6.86],
}
THREE_WAY_COLORS = {
    "Off-policy final → on-policy step 8 (6.56)":        "#F59E0B",
    "Off-policy final → on-policy final (6.41)":          "#3B82F6",
    "Off-policy step 20 → on-policy step 44 (6.62)":     "#10B981",
}

fig4, ax4 = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection="polar"))
draw_radar(ax4, THREE_WAY, THREE_WAY_COLORS)
ax4.legend(
    loc="lower left",
    bbox_to_anchor=(-0.22, -0.15),
    fontsize=9,
    framealpha=0.95,
    edgecolor="#CBD5E1",
    handlelength=2.0,
)
fig4.tight_layout()
save(fig4, "three_way_comparison_radar", out_dir)

# ── Figure 5: best pipeline vs teacher vs base 4B ──
#                                                          SW     MS     DA     SD    Tone
COMPARISON = {
    "Qwen3 4B Fine-tuned (6.62)":     [7.44, 8.13, 5.19, 5.48, 6.86],
    "Qwen3 235B Teacher (7.45)":      [6.11, 8.02, 7.33, 6.93, 8.86],
    "Qwen3 4B Base (5.76)":           [7.24, 7.02, 3.89, 4.86, 5.79],
}
COMPARISON_COLORS = {
    "Qwen3 4B Fine-tuned (6.62)":     "#10B981",
    "Qwen3 235B Teacher (7.45)":      "#3B82F6",
    "Qwen3 4B Base (5.76)":           "#94A3B8",
}
COMPARISON_STYLES = {
    "Qwen3 4B Fine-tuned (6.62)":     "-",
    "Qwen3 235B Teacher (7.45)":      (0, (4, 3)),
    "Qwen3 4B Base (5.76)":           (0, (2, 2)),
}
COMPARISON_ZORDER = {
    "Qwen3 4B Fine-tuned (6.62)":     4,
    "Qwen3 235B Teacher (7.45)":      3,
    "Qwen3 4B Base (5.76)":           2,
}

fig5, ax5 = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection="polar"))
draw_radar(ax5, COMPARISON, COMPARISON_COLORS, COMPARISON_STYLES, COMPARISON_ZORDER)
ax5.legend(
    loc="lower left",
    bbox_to_anchor=(-0.22, -0.15),
    fontsize=9,
    framealpha=0.95,
    edgecolor="#CBD5E1",
    handlelength=2.0,
)
fig5.tight_layout()
save(fig5, "best_vs_teacher_vs_base_radar", out_dir)

print(f"Saved to {out_dir}/")
