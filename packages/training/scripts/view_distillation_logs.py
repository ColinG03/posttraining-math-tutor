#!/usr/bin/env python3
"""View distillation run logs: print stats and plot loss/metric curves."""

import argparse
import json
from pathlib import Path


def load_metrics(log_dir: Path) -> list[dict]:
    """Load metrics.jsonl from a run directory."""
    metrics_path = log_dir / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(f"No metrics.jsonl found in {log_dir}")
    metrics = []
    with open(metrics_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                metrics.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return metrics


def load_config(log_dir: Path) -> dict | None:
    """Load config.json if present."""
    config_path = log_dir / "config.json"
    if not config_path.exists():
        return None
    with open(config_path) as f:
        return json.load(f)


def compute_stats(metrics: list[dict], key: str) -> dict:
    """Compute min/max/mean/std for a metric series."""
    vals = [m[key] for m in metrics if key in m and m[key] is not None]
    if not vals:
        return {}
    return {
        "min": min(vals),
        "max": max(vals),
        "mean": sum(vals) / len(vals),
        "last": vals[-1],
        "n": len(vals),
    }


def print_stats(metrics: list[dict], config: dict | None) -> None:
    """Print summary statistics for the run."""
    run_name = config.get("log_path", "run") if config else "run"
    print(f"\n{'='*60}")
    print(f"  Distillation Run: {run_name}")
    print(f"{'='*60}")
    print(f"  Steps:        {len(metrics)}")
    if metrics:
        first, last = metrics[0], metrics[-1]
        print(f"  Step range:   {first.get('step', '?')} → {last.get('step', '?')}")
        print(f"  Progress:     {last.get('progress/done_frac', 0)*100:.1f}%")

    loss_keys = [
        "teacher_kl",
        "teacher_kl/thinking",
        "teacher_kl/response",
        "optim/kl_sample_train_v1",
        "optim/kl_sample_train_v2",
        "optim/entropy",
    ]
    print(f"\n  Loss / KL metrics:")
    for key in loss_keys:
        s = compute_stats(metrics, key)
        if s:
            print(f"    {key:35} last={s['last']:.6f}  mean={s['mean']:.6f}  min={s['min']:.6f}")

    if metrics:
        if "time/total" in metrics[-1]:
            total_s = metrics[-1]["time/total"]
            print(f"\n  Time:         {total_s/60:.1f} min total")
        if "time/sample" in metrics[-1]:
            print(f"  Sample rate:  {metrics[-1]['time/sample']:.0f} s/batch (last)")
        if "env/all/total_episodes" in metrics[-1]:
            print(f"  Episodes:     {metrics[-1]['env/all/total_episodes']} per batch")
        if "env/all/turns_per_episode" in metrics[-1]:
            print(f"  Turns/ep:     {metrics[-1]['env/all/turns_per_episode']:.1f} (last)")


def plot_metrics(
    metrics: list[dict],
    metric_keys: list[str],
    output_path: Path | None,
    smoothing: int | None,
    title: str | None,
) -> None:
    """Plot selected metrics over steps."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Install with: uv add matplotlib")
        return

    if not metrics:
        print("No metrics to plot.")
        return

    steps = [m["step"] for m in metrics]

    fig, ax = plt.subplots(figsize=(10, 5))
    for key in metric_keys:
        vals = []
        for m in metrics:
            if key in m and m[key] is not None:
                vals.append(m[key])
            else:
                vals.append(float("nan"))
        if all(v != v for v in vals):  # all NaN
            continue

        if smoothing and smoothing > 1:
            smoothed = []
            for i in range(len(vals)):
                start = max(0, i - smoothing + 1)
                window = [v for v in vals[start : i + 1] if v == v]
                smoothed.append(sum(window) / len(window) if window else vals[i])
            vals = smoothed

        label = key.replace("/", " / ")
        if smoothing and smoothing > 1:
            label = f"{label} (sm={smoothing})"
        ax.plot(steps, vals, label=label, alpha=0.9)

    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_title(title or "Distillation metrics")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"\n  Saved plot to {output_path}")
    else:
        plt.show()


def discover_runs(logs_root: Path) -> list[Path]:
    """Find run directories that contain metrics.jsonl."""
    runs = []
    for p in sorted(logs_root.iterdir()):
        if p.is_dir() and (p / "metrics.jsonl").exists():
            runs.append(p)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="View distillation run logs: stats and loss curves"
    )
    parser.add_argument(
        "--log-dir",
        "-l",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "logs" / "off_policy_02",
        help="Path to a run directory containing metrics.jsonl (default: logs/off_policy_02)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Save plot to file instead of displaying",
    )
    parser.add_argument(
        "--metrics",
        "-m",
        type=str,
        default="teacher_kl,teacher_kl/thinking,teacher_kl/response,optim/kl_sample_train_v1,optim/kl_sample_train_v2",
        help="Comma-separated metric keys to plot (default: teacher_kl, teacher_kl/thinking, teacher_kl/response, optim/kl_sample_train_v1, v2)",
    )
    parser.add_argument(
        "--smoothing",
        "-s",
        type=int,
        default=5,
        metavar="N",
        help="Moving average window for smoothed curves (default: 5, 0=disable)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip plotting, only print stats",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available runs in logs dir and exit",
    )
    args = parser.parse_args()

    logs_root = args.log_dir
    if args.list:
        if logs_root.is_dir():
            runs = discover_runs(logs_root)
            if not runs:
                print(f"No runs with metrics.jsonl in {logs_root}")
                return
            print(f"Runs in {logs_root}:")
            for r in runs:
                print(f"  {r.name}")
            return
        print(f"Not a directory: {logs_root}")
        return

    run_dir = args.log_dir
    if not (run_dir / "metrics.jsonl").exists():
        runs = discover_runs(run_dir) if run_dir.is_dir() else []
        if runs:
            run_dir = runs[-1]
            print(f"Using most recent run: {run_dir.name}")
        else:
            print(f"Error: No metrics.jsonl in {args.log_dir}")
            if run_dir.is_dir():
                print("  (Use --list to see available runs)")
            return

    metrics = load_metrics(run_dir)
    config = load_config(run_dir)

    if not metrics:
        print("No metrics found.")
        return

    print_stats(metrics, config)

    if not args.no_plot:
        metric_keys = [k.strip() for k in args.metrics.split(",") if k.strip()]
        plot_metrics(
            metrics,
            metric_keys,
            output_path=args.output,
            smoothing=args.smoothing if args.smoothing else None,
            title=run_dir.name,
        )


if __name__ == "__main__":
    main()
