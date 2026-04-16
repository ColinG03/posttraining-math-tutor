"""
Run on-policy distillation with Socratic tutoring environment.

The tutor model generates responses, a simulated student (Kimi-K2) responds,
and the teacher provides KL distillation signal on the tutor's generated
tokens. This teaches multi-turn conversation management, not just single-turn
style (which off-policy handles).

Typically started from an off-policy checkpoint that already has a Socratic
prior, so on-policy training only needs to teach situational robustness.

Usage:
    # From packages/training/
    uv run python distillation/run_onpolicy_distillation.py \\
        --tutor-model Qwen/Qwen3-8B \\
        --teacher-model Qwen/Qwen3-32B \\
        --student-model moonshotai/Kimi-K2-Thinking \\
        --seeds-file ../data/mathdial_seeds.jsonl \\
        --load-checkpoint-path "tinker://SESSION:train:0/weights/000080" \\
        --learning-rate 1e-5 \\
        --max-tokens 16384 \\
        --log-path ./logs/on_policy_run13

    # Multiple seed files with limits
    uv run python distillation/run_onpolicy_distillation.py \\
        --tutor-model Qwen/Qwen3-8B \\
        --teacher-model Qwen/Qwen3-32B \\
        --student-model moonshotai/Kimi-K2-Thinking \\
        --seeds-files ../data/mathdial_seeds.jsonl 2000 ../data/gsm8k_synthetic_errors.jsonl 3000 \\
        --load-checkpoint-path "tinker://SESSION:train:0/weights/000080" \\
        --learning-rate 1e-5 \\
        --max-tokens 16384
"""

import argparse
import asyncio
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from tinker_cookbook.distillation.train_on_policy import main

from training.distillation.distillation import build_socratic_config, load_system_prompt


def parse_seeds_files_args(args_list: List[str]) -> List[tuple[Path, Optional[int]]]:
    """
    Parse --seeds-files argument list into (file_path, limit) tuples.

    Expected format: file1 [limit1] file2 [limit2] ...
    If a token parses as an int, it's treated as the limit for the preceding file.
    Otherwise it's a new file path.
    """
    result: List[tuple[Path, Optional[int]]] = []
    i = 0
    while i < len(args_list):
        file_path = Path(args_list[i])
        i += 1
        # Check if next token is an integer limit
        if i < len(args_list):
            try:
                limit = int(args_list[i])
                i += 1
            except ValueError:
                limit = None
        else:
            limit = None
        result.append((file_path, limit))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run on-policy distillation with Socratic tutoring environment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start from off-policy checkpoint with MathDial seeds
  uv run python distillation/run_onpolicy_distillation.py \\
      --tutor-model Qwen/Qwen3-8B \\
      --teacher-model Qwen/Qwen3-32B \\
      --student-model moonshotai/Kimi-K2-Thinking \\
      --seeds-file ../data/mathdial_seeds.jsonl \\
      --load-checkpoint-path "tinker://SESSION:train:0/weights/000080" \\
      --learning-rate 1e-5 --max-tokens 16384

  # Multiple seed files (MathDial + GSM8K)
  uv run python distillation/run_onpolicy_distillation.py \\
      --tutor-model Qwen/Qwen3-8B \\
      --teacher-model Qwen/Qwen3-32B \\
      --student-model moonshotai/Kimi-K2-Thinking \\
      --seeds-files ../data/mathdial_seeds.jsonl 2000 ../data/gsm8k_synthetic_errors.jsonl 3000 \\
      --load-checkpoint-path "tinker://SESSION:train:0/weights/000080" \\
      --learning-rate 1e-5 --max-tokens 16384
        """,
    )

    # Model arguments
    parser.add_argument(
        "--tutor-model",
        type=str,
        required=True,
        help="Name of the tutor model being trained (e.g., Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        required=True,
        help="Name of the teacher model for reverse KL (e.g., Qwen/Qwen3-32B)",
    )
    parser.add_argument(
        "--student-model",
        type=str,
        required=True,
        help="Name of the simulated student model (e.g., moonshotai/Kimi-K2-Thinking)",
    )

    # Seed data arguments
    seeds_group = parser.add_mutually_exclusive_group(required=True)
    seeds_group.add_argument(
        "--seeds-file",
        type=Path,
        help="Path to single JSONL file with seed contexts",
    )
    seeds_group.add_argument(
        "--seeds-files",
        nargs="+",
        help="Seed files with optional limits: file1 [limit1] file2 [limit2] ...",
    )
    parser.add_argument(
        "--seeds-limit",
        type=int,
        default=None,
        help="Limit on seeds to load (only with --seeds-file)",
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

    # Training arguments
    parser.add_argument(
        "--max-tokens",
        type=int,
        required=True,
        help="Maximum tokens per generation",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
        help="Learning rate (default: 1e-5, lower than off-policy since "
             "starting from a trained checkpoint)",
    )
    parser.add_argument(
        "--groups-per-batch",
        type=int,
        default=20,
        help="Number of environment groups per batch (default: 20)",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Number of environments per group (default: 1)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=20,
        help="Maximum conversation turns per episode (default: 20)",
    )

    # Logging and checkpoints
    parser.add_argument(
        "--log-path",
        type=str,
        default=None,
        help="Path for logging and checkpoints (default: auto-generated)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=2,
        help="Save checkpoint every N batches (default: 2)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://tinker.thinkingmachines.dev/services/tinker-prod",
        help="Base URL for Tinker API",
    )

    # Prompt configuration
    parser.add_argument(
        "--no-teacher-system-prompt",
        action="store_true",
        default=False,
        help="Disable the teacher system prompt override (teacher sees the "
             "same prompt as the tutor). By default, the teacher sees the "
             "'optimized_v2' Socratic prompt.",
    )
    parser.add_argument(
        "--teacher-system-prompt",
        type=str,
        default=None,
        help="Custom teacher system prompt string. Overrides the default "
             "'optimized_v2' prompt. Use --no-teacher-system-prompt to "
             "disable entirely.",
    )
    parser.add_argument(
        "--tutor-system-prompt",
        type=str,
        default=None,
        help="System prompt for the tutor model. Accepts a named variant "
             "from core/prompts/tutor_system_prompt.json (e.g., 'slim', "
             "'optimized_v2') or a raw prompt string. Default: minimal "
             "prompt with no Socratic instruction.",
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

    args = parser.parse_args()

    # Generate default log path
    if args.log_path is None:
        tutor_safe = args.tutor_model.replace("/", "_").replace(":", "_").replace("-", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.log_path = f"./onpolicy_distillation_results/{timestamp}_{tutor_safe}"

    # Parse seeds_files if provided
    seeds_files = None
    seeds_file = None
    seeds_limit = None

    if args.seeds_files:
        seeds_files = parse_seeds_files_args(args.seeds_files)
        print(f"Using multiple seed files:")
        for file_path, limit in seeds_files:
            print(f"   - {file_path} (limit: {limit if limit is not None else 'unlimited'})")
    else:
        seeds_file = args.seeds_file
        seeds_limit = args.seeds_limit
        print(f"Using single seed file: {seeds_file}")
        if seeds_limit:
            print(f"   Limit: {seeds_limit}")

    # Resolve teacher system prompt: custom > disabled > default (AUTO)
    if args.no_teacher_system_prompt:
        teacher_system_prompt = None
    elif args.teacher_system_prompt is not None:
        teacher_system_prompt = args.teacher_system_prompt
    else:
        teacher_system_prompt = load_system_prompt("optimized_v2")

    # Resolve tutor system prompt (named variant or raw string)
    tutor_system_prompt = None
    if args.tutor_system_prompt is not None:
        try:
            tutor_system_prompt = load_system_prompt(args.tutor_system_prompt)
        except (FileNotFoundError, KeyError):
            tutor_system_prompt = args.tutor_system_prompt

    # Build extra kwargs for Config
    extra_kwargs: dict = {}
    if args.kl_type != "reverse_kl":
        extra_kwargs["kl_type"] = args.kl_type
    if args.renyi_alpha is not None:
        extra_kwargs["renyi_alpha"] = args.renyi_alpha
    if not args.no_load_weights_only:
        extra_kwargs["load_weights_only"] = True
    else:
        extra_kwargs["load_weights_only"] = False

    # Build config
    print("\nBuilding on-policy distillation config...")
    config = build_socratic_config(
        tutor_model_name=args.tutor_model,
        student_model_name=args.student_model,
        teacher_model_name=args.teacher_model,
        learning_rate=args.learning_rate,
        max_tokens=args.max_tokens,
        log_path=args.log_path,
        groups_per_batch=args.groups_per_batch,
        num_envs=args.num_envs,
        max_turns=args.max_turns,
        seeds_file=seeds_file,
        seeds_limit=seeds_limit,
        seeds_files=seeds_files,
        base_url=args.base_url,
        save_every=args.save_every,
        teacher_system_prompt=teacher_system_prompt,
        tutor_system_prompt=tutor_system_prompt,
        load_checkpoint_path=args.load_checkpoint_path,
        **extra_kwargs,
    )

    print(f"\nConfig built successfully!")
    print(f"   Tutor model: {args.tutor_model}")
    print(f"   Teacher model: {args.teacher_model}")
    print(f"   KL type: {args.kl_type}")
    if args.renyi_alpha is not None:
        print(f"   Rényi alpha: {args.renyi_alpha}")
    print(f"   Student model: {args.student_model}")
    print(f"   Learning rate: {args.learning_rate}")
    print(f"   Num envs: {args.num_envs}")
    print(f"   Max turns: {args.max_turns}")
    if args.load_checkpoint_path:
        weights_only = not args.no_load_weights_only
        print(f"   Checkpoint: {args.load_checkpoint_path}")
        print(f"   Load mode: {'weights only (fresh optimizer)' if weights_only else 'full state (weights + optimizer)'}")
    if teacher_system_prompt:
        print(f"   Teacher system prompt: enabled ({len(teacher_system_prompt)} chars)")
    else:
        print(f"   Teacher system prompt: disabled (same as tutor)")
    if tutor_system_prompt:
        print(f"   Tutor system prompt: custom ({len(tutor_system_prompt)} chars)")
    else:
        print(f"   Tutor system prompt: minimal default (no Socratic instruction)")
    print(f"   Log path: {args.log_path}")
    print(f"   Save every: {args.save_every} batches")
    print(f"\nStarting on-policy distillation training...\n")

    asyncio.run(main(config))
