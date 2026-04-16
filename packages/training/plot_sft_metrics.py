"""Plot SFT training metrics from a metrics.jsonl file."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_metrics(metrics_path: Path) -> list[dict]:
    metrics = []
    with open(metrics_path) as f:
        for line in f:
            line = line.strip()
            if line:
                metrics.append(json.loads(line))
    return metrics


def plot_metrics(metrics: list[dict], output_path: Path):
    steps = [m["step"] for m in metrics if "step" in m]
    nll = [m["train_mean_nll"] for m in metrics if "train_mean_nll" in m]
    lr = [m["learning_rate"] for m in metrics if "learning_rate" in m]
    num_tokens = [m["num_tokens"] for m in metrics if "num_tokens" in m]
    num_loss_tokens = [m["num_loss_tokens"] for m in metrics if "num_loss_tokens" in m]
    step_time = [m.get("time/total", 0) for m in metrics if "step" in m]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("SFT Training on MathDial (Qwen3-8B)", fontsize=14, fontweight="bold")

    # 1. NLL loss curve
    ax = axes[0, 0]
    ax.plot(steps[:len(nll)], nll, color="steelblue", alpha=0.4, linewidth=0.8, label="per-step")
    # Rolling average
    if len(nll) > 10:
        window = min(20, len(nll) // 5)
        rolling = np.convolve(nll, np.ones(window) / window, mode="valid")
        ax.plot(steps[window - 1:len(nll)], rolling, color="darkblue", linewidth=2, label=f"rolling avg (w={window})")
    ax.set_xlabel("Step")
    ax.set_ylabel("Mean NLL")
    ax.set_title("Training Loss (Mean NLL)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Learning rate schedule
    ax = axes[0, 1]
    ax.plot(steps[:len(lr)], lr, color="orange", linewidth=1.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(True, alpha=0.3)

    # 3. Tokens per step
    ax = axes[1, 0]
    ax.bar(steps[:len(num_tokens)], num_tokens, alpha=0.3, color="green", label="total tokens", width=1.0)
    ax.bar(steps[:len(num_loss_tokens)], num_loss_tokens, alpha=0.5, color="darkgreen", label="loss tokens", width=1.0)
    ax.set_xlabel("Step")
    ax.set_ylabel("Tokens")
    ax.set_title("Tokens per Batch")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Step time
    ax = axes[1, 1]
    ax.plot(steps[:len(step_time)], step_time, color="coral", linewidth=0.8, alpha=0.6)
    if len(step_time) > 10:
        window = min(20, len(step_time) // 5)
        rolling = np.convolve(step_time, np.ones(window) / window, mode="valid")
        ax.plot(steps[window - 1:len(step_time)], rolling, color="red", linewidth=2, label=f"rolling avg (w={window})")
        ax.legend()
    ax.set_xlabel("Step")
    ax.set_ylabel("Time (s)")
    ax.set_title("Wall Time per Step")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {output_path}")

    # Print summary stats
    print(f"\nTraining Summary:")
    print(f"  Steps: {len(steps)}")
    print(f"  Initial NLL: {nll[0]:.3f}" if nll else "  No NLL data")
    print(f"  Final NLL: {nll[-1]:.3f}" if nll else "")
    if len(nll) > 20:
        print(f"  Mean NLL (first 20): {np.mean(nll[:20]):.3f}")
        print(f"  Mean NLL (last 20): {np.mean(nll[-20:]):.3f}")
    total_time = sum(step_time)
    print(f"  Total wall time: {total_time / 60:.1f} min")
    print(f"  Mean step time: {np.mean(step_time):.1f}s")
    print(f"  Total tokens trained: {sum(num_loss_tokens):,}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Find most recent results dir
        results_dir = Path("sft_results")
        if results_dir.exists():
            dirs = sorted(results_dir.iterdir(), key=lambda p: p.name, reverse=True)
            if dirs:
                metrics_path = dirs[0] / "metrics.jsonl"
            else:
                print("No results found in sft_results/")
                sys.exit(1)
        else:
            print("No sft_results/ directory found")
            sys.exit(1)
    else:
        metrics_path = Path(sys.argv[1])

    if not metrics_path.exists():
        print(f"Metrics file not found: {metrics_path}")
        sys.exit(1)

    print(f"Loading metrics from {metrics_path}")
    metrics = load_metrics(metrics_path)
    output_path = metrics_path.parent / "training_plot.png"
    plot_metrics(metrics, output_path)
