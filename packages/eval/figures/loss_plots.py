import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "figure.dpi": 200,
})

LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "training" / "logs"
OUT_DIR = Path(__file__).resolve().parent

OFFPOLICY_COLOR = "#3B82F6"
ONPOLICY_COLOR = "#10B981"
RAW_ALPHA = 0.25
SMOOTHING_WINDOW = 5


def load_teacher_kl(log_dir: Path, max_step: int | None = None) -> tuple[list[int], list[float]]:
    metrics_path = log_dir / "metrics.jsonl"
    steps, kls = [], []
    with open(metrics_path) as f:
        for line in f:
            row = json.loads(line)
            s = row["step"]
            if max_step is not None and s > max_step:
                break
            steps.append(s)
            kls.append(row["teacher_kl"])
    return steps, kls


def smooth(values: list[float], window: int) -> list[float]:
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(np.mean(values[start : i + 1]))
    return out


def plot_loss(
    offpolicy_dir: Path,
    onpolicy_dir: Path,
    offpolicy_max_step: int | None,
    output_name: str,
):
    off_steps, off_kl = load_teacher_kl(offpolicy_dir, max_step=offpolicy_max_step)
    on_steps, on_kl = load_teacher_kl(onpolicy_dir)

    offset = off_steps[-1] + 1
    on_steps_shifted = [s + offset for s in on_steps]

    all_steps = off_steps + on_steps_shifted
    all_kl = off_kl + on_kl

    all_kl_smooth = smooth(all_kl, SMOOTHING_WINDOW)

    fig, ax = plt.subplots(figsize=(7, 3.5))

    ax.plot(off_steps, off_kl[:len(off_steps)], color=OFFPOLICY_COLOR, alpha=RAW_ALPHA, linewidth=0.8)
    ax.plot(on_steps_shifted, on_kl, color=ONPOLICY_COLOR, alpha=RAW_ALPHA, linewidth=0.8)

    off_smooth = all_kl_smooth[:len(off_steps)]
    on_smooth = all_kl_smooth[len(off_steps):]
    ax.plot(off_steps, off_smooth, color=OFFPOLICY_COLOR, linewidth=2.0, label="Off-policy")
    ax.plot(on_steps_shifted, on_smooth, color=ONPOLICY_COLOR, linewidth=2.0, label="On-policy")

    ax.axvline(x=offset - 0.5, color="#94A3B8", linestyle="--", linewidth=1.2, zorder=1)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Reverse KL Divergence")
    ax.legend(fontsize=9, framealpha=0.95, edgecolor="#CBD5E1")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{output_name}.png", bbox_inches="tight", facecolor="white")
    print(f"  Saved {output_name}.png")


plot_loss(
    offpolicy_dir=LOGS_DIR / "off_policy_non_thinking_4b",
    onpolicy_dir=LOGS_DIR / "on_policy_4b_from_just_offpolicy_kimi",
    offpolicy_max_step=None,
    output_name="loss_offpolicy_final_to_onpolicy_final",
)

plot_loss(
    offpolicy_dir=LOGS_DIR / "off_policy_non_thinking_4b",
    onpolicy_dir=LOGS_DIR / "on_policy_4b_from_offpolicy_step20_kimi",
    offpolicy_max_step=20,
    output_name="loss_offpolicy_step20_to_onpolicy_step44",
)

print(f"Done — saved to {OUT_DIR}/")
