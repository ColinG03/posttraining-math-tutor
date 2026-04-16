#!/usr/bin/env python3
"""
Quick vibe check: compare base Qwen3-8B vs a fine-tuned checkpoint on
live tutoring conversations with Kimi-K2 acting as a simulated student.

Picks random GSM8K problems and runs full multi-turn conversations with
both models, printing them side-by-side for a qualitative comparison.

Usage:
    uv run python eval/vibe_check.py --checkpoint tinker://path/to/checkpoint
    uv run python eval/vibe_check.py --checkpoint tinker://path/to/checkpoint --num-problems 1
    uv run python eval/vibe_check.py --checkpoint tinker://path/to/checkpoint --max-turns 3
"""

import argparse
import asyncio
import json
import os
import random
import sys
import textwrap
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import tinker
from tinker.types import SamplingParams
from tinker_cookbook import renderers
from tinker_cookbook.model_info import get_recommended_renderer_name
from tinker_cookbook.tokenizer_utils import get_tokenizer

packages_dir = Path(__file__).resolve().parent.parent
if str(packages_dir) not in sys.path:
    sys.path.insert(0, str(packages_dir))

from eval.utils import parse_reasoning_blocks
from eval.llm_judge.prompts import (
    build_student_system_prompt,
    build_tutor_system_prompt,
    get_all_student_profiles,
    STUDENT_SOLVED_TOKEN,
)
from eval.llm_judge.response_generation import check_if_solved, clean_student_response

DEFAULT_SYSTEM_PROMPT = "You are a tutor helping a student learn math."
DEFAULT_DATASET = Path(__file__).parent / "datasets" / "gsm8k_test_1000.jsonl"
STUDENT_MODEL = "moonshotai/Kimi-K2-Thinking"

BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def wrap(text: str, indent: str = "  ", width: int = 100) -> str:
    return textwrap.fill(text, width=width, initial_indent=indent, subsequent_indent=indent)


def load_problems(dataset_path: Path, num: int) -> list[dict]:
    problems = []
    with open(dataset_path) as f:
        for line in f:
            line = line.strip()
            if line:
                problems.append(json.loads(line))
    return random.sample(problems, min(num, len(problems)))


def init_model(service_client, model_name, base_model_name=None):
    """Initialize a model. For tinker:// checkpoints, pass base_model_name
    so the tokenizer/renderer are loaded from the base model on HuggingFace."""
    tokenizer_model = base_model_name if model_name.startswith("tinker://") else model_name
    if base_model_name and model_name.startswith("tinker://"):
        print(f"  (using {base_model_name} for tokenizer/renderer)")
    tokenizer = get_tokenizer(tokenizer_model)
    renderer_name = get_recommended_renderer_name(tokenizer_model)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    if model_name.startswith("tinker://"):
        sampling_client = service_client.create_sampling_client(model_path=model_name)
    else:
        sampling_client = service_client.create_sampling_client(base_model=model_name)
    return sampling_client, tokenizer, renderer


async def generate_tutor_response(client, renderer, tokenizer, system_prompt, history):
    """Generate a tutor response given conversation history (list of ConversationMessage-like dicts)."""
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})

    formatted_prompt = renderer.build_generation_prompt(messages, role="tutor")
    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=8192,
        stop=renderer.get_stop_sequences(),
    )
    result = await client.sample_async(
        prompt=formatted_prompt, sampling_params=sampling_params, num_samples=1
    )
    raw_output = ""
    for sequence in result.sequences:
        raw_output = tokenizer.decode(sequence.tokens)
    content, thinking = parse_reasoning_blocks(raw_output)
    return content, thinking


async def generate_student_response(client, renderer, tokenizer, system_prompt, history):
    """Generate a student response using Kimi-K2."""
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})

    formatted_prompt = renderer.build_generation_prompt(messages, role="student")
    sampling_params = SamplingParams(
        temperature=0.9,
        max_tokens=8192,
        stop=renderer.get_stop_sequences(),
    )
    result = await client.sample_async(
        prompt=formatted_prompt, sampling_params=sampling_params, num_samples=1
    )
    raw_output = ""
    for sequence in result.sequences:
        raw_output = tokenizer.decode(sequence.tokens)
    content, thinking = parse_reasoning_blocks(raw_output)
    solved = check_if_solved(content)
    content = clean_student_response(content)
    return content, thinking, solved


async def run_conversation(
    tutor_client, tutor_renderer, tutor_tokenizer,
    student_client, student_renderer, student_tokenizer,
    tutor_system_prompt, student_system_prompt,
    max_turns, show_thinking, label,
):
    """Run a full multi-turn conversation and return the message history."""
    history = []

    for turn in range(1, max_turns + 1):
        # Student turn
        student_content, student_thinking, solved = await generate_student_response(
            student_client, student_renderer, student_tokenizer,
            student_system_prompt, history,
        )
        history.append({"role": "student", "content": student_content, "thinking": student_thinking, "turn": turn})

        print(f"\n{YELLOW}  [{label}] STUDENT (turn {turn}):{RESET}")
        if show_thinking and student_thinking:
            truncated = student_thinking[:300] + ("..." if len(student_thinking) > 300 else "")
            print(f"{DIM}{wrap(truncated, indent='    [thinking] ')}{RESET}")
        print(wrap(student_content, indent="    "))

        if solved:
            print(f"    {CYAN}(student solved the problem){RESET}")
            break

        # Tutor turn
        tutor_content, tutor_thinking = await generate_tutor_response(
            tutor_client, tutor_renderer, tutor_tokenizer,
            tutor_system_prompt, history,
        )
        history.append({"role": "tutor", "content": tutor_content, "thinking": tutor_thinking, "turn": turn})

        print(f"\n  {CYAN}[{label}] TUTOR (turn {turn}):{RESET}")
        if show_thinking and tutor_thinking:
            truncated = tutor_thinking[:300] + ("..." if len(tutor_thinking) > 300 else "")
            print(f"{DIM}{wrap(truncated, indent='    [thinking] ')}{RESET}")
        print(wrap(tutor_content, indent="    "))

    return history


async def run_problem(
    problem, student_profile,
    base_model, ft_model,
    student_client, student_renderer, student_tokenizer,
    system_prompt, max_turns, show_thinking,
):
    base_client, base_tok, base_rend, base_name = base_model
    ft_client, ft_tok, ft_rend, ft_name = ft_model

    problem_text = problem["question"]
    expected_answer = problem.get("answer", "?")

    tutor_system = f"{system_prompt}\n\n# Current Math Problem\n{problem_text}"
    student_system = build_student_system_prompt(student_profile, problem_text)

    print(f"\n{BOLD}{'=' * 100}{RESET}")
    print(f"  {BOLD}PROBLEM:{RESET} {problem.get('id', 'unknown')}")
    print(wrap(problem_text))
    print(f"  {DIM}Expected answer: {expected_answer}{RESET}")
    print(f"  {DIM}Student profile: {student_profile[:80]}...{RESET}")
    print(f"{'=' * 100}")

    # Run both conversations sequentially so the output is readable
    # (each conversation prints as it goes)
    print(f"\n{BLUE}{'─' * 100}")
    print(f"  BASE MODEL: {base_name}")
    print(f"{'─' * 100}{RESET}")
    base_history = await run_conversation(
        base_client, base_rend, base_tok,
        student_client, student_renderer, student_tokenizer,
        tutor_system, student_system,
        max_turns, show_thinking, f"{BLUE}BASE{RESET}",
    )

    print(f"\n{GREEN}{'─' * 100}")
    print(f"  FINE-TUNED: {ft_name}")
    print(f"{'─' * 100}{RESET}")
    ft_history = await run_conversation(
        ft_client, ft_rend, ft_tok,
        student_client, student_renderer, student_tokenizer,
        tutor_system, student_system,
        max_turns, show_thinking, f"{GREEN}FT{RESET}",
    )

    return base_history, ft_history


async def main():
    parser = argparse.ArgumentParser(
        description="Vibe check: compare base vs fine-tuned model with live Kimi-K2 student",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
        Examples:
          uv run python eval/vibe_check.py --checkpoint tinker://path/to/checkpoint
          uv run python eval/vibe_check.py --checkpoint tinker://path/to/checkpoint --num-problems 1 --max-turns 3
          uv run python eval/vibe_check.py --checkpoint tinker://path/to/checkpoint --system-prompt "You are a math tutor."
        """),
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="Fine-tuned model name or tinker:// checkpoint path",
    )
    parser.add_argument(
        "--base-model", default="Qwen/Qwen3-8B",
        help="Base model name (default: Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--num-problems", type=int, default=2,
        help="Number of problems to run (default: 2)",
    )
    parser.add_argument(
        "--max-turns", type=int, default=5,
        help="Max conversation turns per problem (default: 5)",
    )
    parser.add_argument(
        "--system-prompt", default=DEFAULT_SYSTEM_PROMPT,
        help=f'Tutor system prompt (default: "{DEFAULT_SYSTEM_PROMPT}")',
    )
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET,
        help="Path to GSM8K JSONL dataset",
    )
    parser.add_argument(
        "--no-thinking", action="store_true",
        help="Hide model thinking/reasoning",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducible problem selection",
    )
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    api_key = os.getenv("TINKER_API_KEY")
    if not api_key:
        print("Error: TINKER_API_KEY not set. Add it to packages/.env or export it.")
        sys.exit(1)

    service_client = tinker.ServiceClient(api_key=api_key)

    print(f"Initializing base model: {args.base_model}")
    base_client, base_tok, base_rend = init_model(service_client, args.base_model)

    print(f"Initializing fine-tuned model: {args.checkpoint}")
    ft_client, ft_tok, ft_rend = init_model(
        service_client, args.checkpoint, base_model_name=args.base_model
    )

    print(f"Initializing student model: {STUDENT_MODEL}")
    student_client, student_tok, student_rend = init_model(service_client, STUDENT_MODEL)

    # Load problems
    if not args.dataset.exists():
        print(f"Error: Dataset not found at {args.dataset}")
        sys.exit(1)
    problems = load_problems(args.dataset, args.num_problems)
    profiles = get_all_student_profiles()

    print(f"\n{BOLD}{'=' * 100}{RESET}")
    print(f"  {BOLD}VIBE CHECK{RESET}")
    print(f"  Base:       {args.base_model}")
    print(f"  Fine-tuned: {args.checkpoint}")
    print(f"  Student:    {STUDENT_MODEL}")
    print(f"  Problems:   {len(problems)}")
    print(f"  Max turns:  {args.max_turns}")
    print(f"  Prompt:     \"{args.system_prompt}\"")
    print(f"{'=' * 100}")

    for i, problem in enumerate(problems):
        profile = profiles[i % len(profiles)]
        await run_problem(
            problem, profile,
            (base_client, base_tok, base_rend, args.base_model),
            (ft_client, ft_tok, ft_rend, args.checkpoint),
            student_client, student_rend, student_tok,
            args.system_prompt, args.max_turns,
            not args.no_thinking,
        )

    print(f"\n{BOLD}{'=' * 100}")
    print(f"  VIBE CHECK COMPLETE")
    print(f"{'=' * 100}{RESET}\n")


if __name__ == "__main__":
    asyncio.run(main())
