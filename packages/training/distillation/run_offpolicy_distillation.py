"""
Run off-policy distillation with pre-existing conversation trajectories.

Uses conversation trajectories from MathDial and SocraticMATH (processed via
packages/data/scripts/process_*_offpolicy.py). Standard outputs live in
packages/data/processed/.

Usage:
    # 1. Process datasets first (from packages/data):
    #    uv run python scripts/process_mathdial_offpolicy.py
    #    uv run python scripts/process_socraticmath_offpolicy.py
    #    uv run python scripts/convert_to_offpolicy_format.py  # optional: validate + unify

    # 2. Run off-policy distillation (from packages/training):
    uv run python distillation/run_offpolicy_distillation.py \\
        --tutor-model Qwen3-8B \\
        --teacher-model Qwen3-35B-A22B-Instruct \\
        --conversations-files ../data/processed/mathdial_offpolicy.jsonl 2000 ../data/processed/socraticmath_offpolicy.jsonl 3000 \\
        --log-path ./logs/offpolicy_distillation_run_001 \\
        --learning-rate 1e-5 \\
        --max-tokens 2048

    # Or single unified file:
    uv run python distillation/run_offpolicy_distillation.py \\
        --conversations-file ../data/processed/unified_offpolicy.jsonl \\
        ...

Performance / sample latency:
    The "sample" phase (tutor generates, teacher computes logprobs) dominates runtime.
    To reduce latency:
    - Use a smaller teacher for smoke tests (e.g., Qwen3-32B instead of 235B)
    - Reduce --max-tokens if tutor responses are typically shorter
    - Increase --groups-per-batch to amortize per-batch overhead (more parallel envs)
"""

import argparse
import asyncio
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from tinker_cookbook.distillation.train_on_policy import main

from training.distillation.distillation import build_offpolicy_socratic_config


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
        description="Run off-policy distillation with pre-existing conversation trajectories",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard paths (packages/data/processed/)
  uv run python distillation/run_offpolicy_distillation.py \\
      --conversations-file ../data/processed/unified_offpolicy.jsonl \\
      --tutor-model Qwen3-8B --teacher-model Qwen3-35B-A22B-Instruct \\
      --max-tokens 2048

  # Multiple files with limits
  uv run python distillation/run_offpolicy_distillation.py \\
      --conversations-files ../data/processed/mathdial_offpolicy.jsonl 2000 ../data/processed/socraticmath_offpolicy.jsonl 3000 \\
      --tutor-model Qwen3-8B --teacher-model Qwen3-35B-A22B-Instruct \\
      --max-tokens 2048
        """,
    )
    
    # Model arguments
    parser.add_argument(
        "--tutor-model",
        type=str,
        required=True,
        help="Name of the tutor model (student being trained, e.g., Qwen3-8B)",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        required=True,
        help="Name of the teacher model for reverse KL (e.g., Qwen3-35B-A22B-Instruct)",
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
        help="Maximum tokens per generation",
    )
    parser.add_argument(
        "--log-path",
        type=str,
        default=None,
        help="Path for logging and checkpoints (default: ./offpolicy_distillation_results/{date}_{tutor_model})",
    )
    
    # Optional arguments
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate for training (default: 2e-4)",
    )
    parser.add_argument(
        "--groups-per-batch",
        type=int,
        default=10,
        help="Number of environment groups per batch",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://tinker.thinkingmachines.dev/services/tinker-prod",
        help="Base URL for Tinker API (not the OAI inference URL). Default: https://tinker.thinkingmachines.dev/services/tinker-prod",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=20,
        help="Save checkpoint every N batches (default: 20)",
    )
    parser.add_argument(
        "--reasoning-weight",
        type=float,
        default=None,
        help="KL penalty multiplier for reasoning tokens between <think> and </think> (default: 1.0 in Config, omit to use default)",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Number of environments per group (default: 1). Values >1 enable GRPO "
             "contrastive signal on env rewards, but env rewards are currently always 0.",
    )
    parser.add_argument(
        "--no-teacher-system-prompt",
        action="store_true",
        default=False,
        help="Disable the teacher system prompt override (teacher sees the same prompt as the student). "
             "By default, the teacher sees the 'optimized_v2' Socratic prompt from core/prompts/.",
    )
    parser.add_argument(
        "--teacher-system-prompt",
        type=str,
        default=None,
        help="Custom teacher system prompt string. Overrides the default 'optimized_v2' prompt. "
             "Use --no-teacher-system-prompt to disable entirely.",
    )
    parser.add_argument(
        "--student-system-prompt",
        type=str,
        default=None,
        help="Socratic system prompt for the student (tutor being trained). Accepts a named "
             "variant from core/prompts/tutor_system_prompt.json (e.g., 'slim', 'optimized_v2') "
             "or a raw prompt string. If not provided, uses the default minimal prompt.",
    )

    parser.add_argument(
        "--kl-type",
        type=str,
        default="reverse_kl",
        choices=["reverse_kl", "jsd", "reverse_renyi"],
        help="Divergence type: 'reverse_kl' (default), 'jsd' (Jensen-Shannon), "
             "or 'reverse_renyi' (requires --renyi-alpha)",
    )
    parser.add_argument(
        "--renyi-alpha",
        type=float,
        default=None,
        help="Alpha parameter for reverse Rényi divergence. Required when --kl-type=reverse_renyi. "
             "Must be > 0 and != 1. Alpha < 1 is mass-covering, alpha > 1 is mode-seeking.",
    )

    # Checkpoint loading
    parser.add_argument(
        "--load-checkpoint-path",
        type=str,
        default=None,
        help="Tinker checkpoint path to initialize weights from (e.g., "
             "tinker://SESSION:train:0/weights/000080). Must use a "
             "weights/ (state) path, not sampler_weights/. By default "
             "loads weights only (fresh optimizer). Use "
             "--no-load-weights-only to also restore optimizer state.",
    )
    parser.add_argument(
        "--no-load-weights-only",
        action="store_true",
        default=False,
        help="When loading a checkpoint, also restore optimizer state "
             "(default: fresh optimizer for new training dynamics).",
    )
    
    args = parser.parse_args()
    
    # Generate default log path if not provided
    if args.log_path is None:
        # Create a sanitized tutor model name for the path
        tutor_model_safe = args.tutor_model.replace("/", "_").replace(":", "_").replace("-", "_")
        # Format: YYYYMMDD_HHMMSS
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.log_path = f"./offpolicy_distillation_results/{timestamp}_{tutor_model_safe}"
    
    # Parse conversations_files if provided
    conversations_files = None
    conversations_file = None
    conversations_limit = None
    
    if args.conversations_files:
        conversations_files = parse_conversations_files_args(args.conversations_files)
        print(f"📂 Using multiple conversation files:")
        for file_path, limit in conversations_files:
            print(f"   - {file_path} (limit: {limit if limit is not None else 'unlimited'})")
    else:
        conversations_file = args.conversations_file
        conversations_limit = args.conversations_limit
        print(f"📂 Using single conversation file: {conversations_file}")
        if conversations_limit:
            print(f"   Limit: {conversations_limit}")
    
    # Resolve teacher system prompt: custom > disabled > default (AUTO)
    if args.no_teacher_system_prompt:
        teacher_system_prompt = None
    elif args.teacher_system_prompt is not None:
        teacher_system_prompt = args.teacher_system_prompt
    else:
        teacher_system_prompt = "AUTO"
    
    # Build config
    print("\n🔧 Building off-policy distillation config...")
    extra_kwargs: dict = {}
    if args.kl_type != "reverse_kl":
        extra_kwargs["kl_type"] = args.kl_type
    if args.renyi_alpha is not None:
        extra_kwargs["renyi_alpha"] = args.renyi_alpha
    if args.reasoning_weight is not None:
        extra_kwargs["reasoning_kl_multiplier"] = args.reasoning_weight
    if args.load_checkpoint_path:
        extra_kwargs["load_checkpoint_path"] = args.load_checkpoint_path
        if not args.no_load_weights_only:
            extra_kwargs["load_weights_only"] = True
        else:
            extra_kwargs["load_weights_only"] = False

    config = build_offpolicy_socratic_config(
        tutor_model_name=args.tutor_model,
        teacher_model_name=args.teacher_model,
        learning_rate=args.learning_rate,
        max_tokens=args.max_tokens,
        log_path=args.log_path,
        groups_per_batch=args.groups_per_batch,
        num_envs=args.num_envs,
        conversations_file=conversations_file,
        conversations_limit=conversations_limit,
        conversations_files=conversations_files,
        base_url=args.base_url,
        save_every=args.save_every,
        teacher_system_prompt=teacher_system_prompt,
        student_system_prompt=args.student_system_prompt,
        **extra_kwargs,
    )
    
    print(f"\n✅ Config built successfully!")
    print(f"   Tutor model: {args.tutor_model}")
    print(f"   Teacher model: {args.teacher_model}")
    print(f"   KL type: {args.kl_type}")
    if args.renyi_alpha is not None:
        print(f"   Rényi alpha: {args.renyi_alpha}")
    print(f"   Learning rate: {args.learning_rate}")
    if args.reasoning_weight is not None:
        print(f"   Reasoning weight: {args.reasoning_weight}")
    print(f"   Num envs: {args.num_envs}")
    if config.teacher_system_prompt:
        print(f"   Teacher system prompt: enabled ({len(config.teacher_system_prompt)} chars)")
    else:
        print(f"   Teacher system prompt: disabled (teacher sees same prompt as student)")
    if args.student_system_prompt:
        print(f"   Student system prompt: '{args.student_system_prompt}' ({len(config.dataset_configs[0].dataset_builder.student_system_prompt or '')} chars)")
    else:
        print(f"   Student system prompt: default (minimal)")
    if args.load_checkpoint_path:
        weights_only = not args.no_load_weights_only
        print(f"   Checkpoint: {args.load_checkpoint_path}")
        print(f"   Load mode: {'weights only (fresh optimizer)' if weights_only else 'full state (weights + optimizer)'}")
    print(f"   Log path: {args.log_path}")
    print(f"   Save every: {args.save_every} batches")
    print(f"\n🚀 Starting off-policy distillation training...\n")
    
    # Run training
    asyncio.run(main(config))
