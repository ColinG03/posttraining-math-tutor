"""
Run pure SFT (supervised fine-tuning) on pre-existing conversation trajectories.

Trains the tutor model with standard cross-entropy loss on conversation data,
without any teacher distillation signal. Uses tinker_cookbook's supervised
learning pipeline.

Usage:
    # 1. Process datasets first (from packages/data):
    #    uv run python scripts/process_mathdial_offpolicy.py

    # 2. Run SFT training (from packages/training):
    uv run python distillation/run_sft.py \\
        --tutor-model Qwen/Qwen3-8B \\
        --conversations-file ../data/processed/mathdial_offpolicy.jsonl \\
        --max-tokens 2048 \\
        --learning-rate 1e-5

    # Or multiple files with limits:
    uv run python distillation/run_sft.py \\
        --tutor-model Qwen/Qwen3-8B \\
        --conversations-files ../data/processed/mathdial_offpolicy.jsonl 2000 ../data/processed/socraticmath_offpolicy.jsonl 3000 \\
        --max-tokens 2048
"""

import argparse
import asyncio
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from tinker_cookbook.supervised.train import main

from training.distillation.distillation import build_sft_config


def parse_conversations_files_args(args_list: List[str]) -> List[tuple[Path, Optional[int]]]:
    """
    Parse conversations_files argument list into list of (file_path, limit) tuples.

    Expected format: [file1, limit1, file2, limit2, ...]
    If limit is missing for a file, it defaults to None (no limit).
    """
    if len(args_list) % 2 == 1:
        # Odd number of args - last one is a file without limit
        result = []
        for i in range(0, len(args_list) - 1, 2):
            file_path = Path(args_list[i])
            limit = int(args_list[i + 1]) if args_list[i + 1] != "None" else None
            result.append((file_path, limit))
        # Add last file without limit
        result.append((Path(args_list[-1]), None))
        return result
    else:
        # Even number of args - pairs of (file, limit)
        result = []
        for i in range(0, len(args_list), 2):
            file_path = Path(args_list[i])
            limit = int(args_list[i + 1]) if args_list[i + 1] != "None" else None
            result.append((file_path, limit))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run pure SFT training on pre-existing conversation trajectories",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single file
  uv run python distillation/run_sft.py \\
      --tutor-model Qwen/Qwen3-8B \\
      --conversations-file ../data/processed/mathdial_offpolicy.jsonl \\
      --max-tokens 2048

  # Multiple files with limits
  uv run python distillation/run_sft.py \\
      --tutor-model Qwen/Qwen3-8B \\
      --conversations-files ../data/processed/mathdial_offpolicy.jsonl 2000 ../data/processed/socraticmath_offpolicy.jsonl 3000 \\
      --max-tokens 2048
        """,
    )

    # Model arguments
    parser.add_argument(
        "--tutor-model",
        type=str,
        required=True,
        help="Name of the tutor model being trained (e.g., Qwen/Qwen3-8B)",
    )

    # Data arguments
    conversations_group = parser.add_mutually_exclusive_group(required=True)
    conversations_group.add_argument(
        "--conversations-file",
        type=Path,
        help="Path to single JSONL file with conversation trajectories",
    )
    conversations_group.add_argument(
        "--conversations-files",
        nargs="+",
        help="List of conversation files with optional limits: file1 limit1 file2 limit2 ...",
    )
    parser.add_argument(
        "--conversations-limit",
        type=int,
        default=None,
        help="Optional limit on number of conversations to load (only used with --conversations-file)",
    )

    # Training arguments
    parser.add_argument(
        "--max-tokens",
        type=int,
        required=True,
        help="Maximum token length per training example",
    )
    parser.add_argument(
        "--log-path",
        type=str,
        default=None,
        help="Path for logging and checkpoints (default: ./sft_results/{date}_{tutor_model})",
    )

    # Optional arguments
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate for training (default: 2e-4)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of training examples per batch (default: 10)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://tinker.thinkingmachines.dev/services/tinker-prod",
        help="Base URL for Tinker API. Default: https://tinker.thinkingmachines.dev/services/tinker-prod",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=20,
        help="Save checkpoint every N batches (default: 20)",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)",
    )

    args = parser.parse_args()

    # Generate default log path if not provided
    if args.log_path is None:
        tutor_model_safe = args.tutor_model.replace("/", "_").replace(":", "_").replace("-", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.log_path = f"./sft_results/{timestamp}_{tutor_model_safe}"

    # Parse conversations_files if provided
    conversations_files = None
    conversations_file = None
    conversations_limit = None

    if args.conversations_files:
        conversations_files = parse_conversations_files_args(args.conversations_files)
        print(f"Using multiple conversation files:")
        for file_path, limit in conversations_files:
            print(f"   - {file_path} (limit: {limit if limit is not None else 'unlimited'})")
    else:
        conversations_file = args.conversations_file
        conversations_limit = args.conversations_limit
        print(f"Using single conversation file: {conversations_file}")
        if conversations_limit:
            print(f"   Limit: {conversations_limit}")

    # Build config (this also loads data and creates datums)
    print("\nBuilding SFT config...")

    config = build_sft_config(
        tutor_model_name=args.tutor_model,
        learning_rate=args.learning_rate,
        max_tokens=args.max_tokens,
        log_path=args.log_path,
        batch_size=args.batch_size,
        conversations_file=conversations_file,
        conversations_limit=conversations_limit,
        conversations_files=conversations_files,
        base_url=args.base_url,
        save_every=args.save_every,
        num_epochs=args.num_epochs,
    )

    print(f"\nConfig built successfully!")
    print(f"   Tutor model: {args.tutor_model}")
    print(f"   Learning rate: {args.learning_rate}")
    print(f"   Loss: cross_entropy (pure SFT)")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Num epochs: {args.num_epochs}")
    print(f"   Log path: {args.log_path}")
    print(f"   Save every: {args.save_every} batches")
    print(f"\nStarting SFT training...\n")

    # Run training
    asyncio.run(main(config))
