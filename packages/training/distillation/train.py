#!/usr/bin/env python3
"""
Entry point for running Socratic distillation training.

Trains Qwen3:8B to be a math tutor by distilling from Qwen3:235B
using Kimi-K2 as a simulated student.

Usage:
    # Default settings (100 seeds, 5 max turns)
    uv run python distillation/train.py

    # Custom settings
    uv run python distillation/train.py --seeds-limit 500 --max-turns 10 --lr 5e-5

    # Dry run (just print config, don't train)
    uv run python distillation/train.py --dry-run
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

# Add packages directory to path for imports
script_dir = Path(__file__).resolve().parent
packages_dir = script_dir.parent.parent
if str(packages_dir) not in sys.path:
    sys.path.insert(0, str(packages_dir))

from training.distillation.run_distillation import build_socratic_config

try:
    from tinker_cookbook.distillation.train_on_policy import main
except ImportError:
    print("Error: tinker_cookbook not found. Install with: uv sync")
    sys.exit(1)


# Default student profile
DEFAULT_STUDENT_PROFILE = """You are a middle school student working on math word problems.
You sometimes get confused by multi-step problems and need guidance.
You're eager to learn but can get frustrated when you don't understand.
You appreciate encouragement and clear explanations.
When you understand something, you try to explain your thinking."""


async def run_training(args):
    """Run the distillation training."""

    # Determine seed file path
    if args.seeds_file:
        seeds_file = Path(args.seeds_file)
    else:
        # Default to gsm8k_synthetic_errors.jsonl in packages/data/
        seeds_file = packages_dir / "data" / "gsm8k_synthetic_errors.jsonl"

    if not seeds_file.exists():
        print(f"Error: Seeds file not found: {seeds_file}")
        print("Generate seeds first with: uv run python scripts/gsm8k_synthetic_errors.py")
        sys.exit(1)

    # Create log directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = args.log_path or f"./experiments/distillation/run_{timestamp}"

    print("=" * 80)
    print("SOCRATIC DISTILLATION TRAINING")
    print("=" * 80)
    print()
    print("Configuration:")
    print(f"  Tutor (training):    {args.tutor_model}")
    print(f"  Student (Kimi-K2):   {args.student_model}")
    print(f"  Teacher (KL guide):  {args.teacher_model}")
    print()
    print(f"  Seeds file:          {seeds_file}")
    print(f"  Seeds limit:         {args.seeds_limit or 'all'}")
    print(f"  Max turns:           {args.max_turns}")
    print(f"  Groups per batch:    {args.groups_per_batch}")
    print(f"  Learning rate:       {args.lr}")
    print(f"  Max tokens:          {args.max_tokens}")
    print(f"  LoRA rank:           32 (hardcoded)")
    print(f"  KL penalty coef:     1.0 (hardcoded)")
    print()
    print(f"  Log path:            {log_path}")
    print()

    # Build config
    config = build_socratic_config(
        tutor_model_name=args.tutor_model,
        student_model_name=args.student_model,
        teacher_model_name=args.teacher_model,
        learning_rate=args.lr,
        max_tokens=args.max_tokens,
        log_path=log_path,
        groups_per_batch=args.groups_per_batch,
        num_envs=1,
        max_turns=args.max_turns,
        seeds_file=seeds_file,
        seeds_limit=args.seeds_limit,
    )

    if args.dry_run:
        print("DRY RUN - Config created successfully. Exiting without training.")
        print()
        print("To run training, remove the --dry-run flag.")
        return

    print("Starting training...")
    print("=" * 80)
    print()

    # Run training
    await main(config)

    print()
    print("=" * 80)
    print("Training complete!")
    print(f"Logs and checkpoints saved to: {log_path}")
    print("=" * 80)


def main_cli():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run Socratic distillation training for math tutoring"
    )

    # Model configuration
    parser.add_argument(
        "--tutor-model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Tutor model to train (default: Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--student-model",
        type=str,
        default="moonshotai/Kimi-K2-Thinking",
        help="Simulated student model (default: moonshotai/Kimi-K2-Thinking)",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        default="Qwen/Qwen3-235B-A22B-Instruct-2507",
        help="Teacher model for KL penalty (default: Qwen/Qwen3-235B-A22B-Instruct-2507)",
    )

    # Data configuration
    parser.add_argument(
        "--seeds-file",
        type=str,
        default=None,
        help="Path to seeds JSONL file (default: packages/data/gsm8k_synthetic_errors.jsonl)",
    )
    parser.add_argument(
        "--seeds-limit",
        type=int,
        default=100,
        help="Number of seeds to use (default: 100)",
    )

    # Training configuration
    parser.add_argument(
        "--max-turns",
        type=int,
        default=5,
        help="Maximum conversation turns per episode (default: 5)",
    )
    parser.add_argument(
        "--groups-per-batch",
        type=int,
        default=4,
        help="Number of environment groups per batch (default: 4)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum tokens per generation (default: 2048)",
    )

    # Output configuration
    parser.add_argument(
        "--log-path",
        type=str,
        default=None,
        help="Path for logs and checkpoints (default: ./experiments/distillation/run_<timestamp>)",
    )

    # Utility flags
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print config and exit without training",
    )

    args = parser.parse_args()

    # Check for API key
    if not os.getenv("TINKER_API_KEY"):
        print("Error: TINKER_API_KEY environment variable not set")
        print("Set it in packages/training/.env or export it")
        sys.exit(1)

    # Run training
    asyncio.run(run_training(args))


if __name__ == "__main__":
    main_cli()
