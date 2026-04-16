"""
Generate multi-turn teacher trajectories for Phase 2 (teacher-synthetic) off-policy training.

The teacher model plays the tutor role; a simulated student model responds. This produces
JSONL output in the same ConversationTrajectory format used by MathDial off-policy data,
so it can be fed directly into run_offpolicy_distillation.py as Phase 2 data.

Phase 2 workflow:
  1. Run this script to pre-generate teacher trajectories.
  2. Feed the output JSONL to run_offpolicy_distillation.py with --kl-type jsd
     and --load-checkpoint-path <phase1_ckpt>.

Usage:
    # From packages/training/
    uv run python distillation/generate_teacher_trajectories.py \\
        --seeds-file ../data/processed/mathdial_seeds.jsonl \\
        --output-file ../data/processed/teacher_synthetic.jsonl \\
        --teacher-model Qwen/Qwen3-235B-A22B-Instruct \\
        --student-model moonshotai/Kimi-K2-Thinking \\
        --num-turns 4 \\
        --limit 1000

    # Smoke test (5 seeds, inspect output)
    uv run python distillation/generate_teacher_trajectories.py \\
        --seeds-file ../data/processed/mathdial_seeds.jsonl \\
        --output-file /tmp/teacher_synthetic_test.jsonl \\
        --teacher-model Qwen/Qwen3-32B \\
        --student-model moonshotai/Kimi-K2-Thinking \\
        --num-turns 3 \\
        --limit 5
"""

import argparse
import asyncio
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.completers import TinkerMessageCompleter
from tinker_cookbook.model_info import get_recommended_renderer_name
from tinker_cookbook.renderers import get_text_content
from tinker_cookbook.tokenizer_utils import get_tokenizer

# Allow running from packages/ root or packages/training/
script_dir = Path(__file__).resolve().parent
packages_dir = script_dir.parent.parent.parent
if str(packages_dir) not in sys.path:
    sys.path.insert(0, str(packages_dir))

from training.distillation.distillation import (
    get_random_student_profile,
    load_system_prompt,
)
from training.distillation.socratic_env import (
    SeedContext,
    load_seeds_from_jsonl,
    build_tutor_convo_prefix,
)

try:
    from data.offpolicy_types import ConversationMessage, ConversationTrajectory
except ImportError:
    from packages.data.offpolicy_types import ConversationMessage, ConversationTrajectory

# llm_judge ConversationMessage is what SimulatedStudent.generate_student_turn expects
# (has role="tutor"/"student"). Aliased to avoid collision with offpolicy ConversationMessage.
from eval.llm_judge.llm_judge_types import ConversationMessage as LLMConversationMessage
from eval.llm_judge.providers import TinkerProvider
from eval.llm_judge.simulated_student import SimulatedStudent

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think(?:ing)?>.*$", re.DOTALL)


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks from a string, including truncated ones."""
    text = _THINK_TAG_RE.sub("", text)
    text = _UNCLOSED_THINK_RE.sub("", text)
    return text.strip()


def _for_history(response: dict) -> str:
    """
    Extract plain text from a completer response for use in conversation histories.

    Strips both structured thinking parts (via get_text_content) and inline
    <think>...</think> tags that some models emit as raw text. The result is
    always a clean, plain string safe to pass back to build_generation_prompt.
    """
    return _strip_think_tags(get_text_content(response))


def _for_jsonl_teacher(response: dict) -> str:
    """
    Extract teacher content for saving to the JSONL output.

    Handles structured thinking parts (get_text_content) but keeps any inline
    <think>...</think> tags — these are the reasoning traces the student model
    will be distilled against during Phase 2 training.
    """
    return get_text_content(response)




async def generate_trajectory(
    seed: SeedContext,
    teacher_completer: TinkerMessageCompleter,
    simulated_student: SimulatedStudent,
    num_turns: int,
    teacher_system_prompt: Optional[str],
    temperature: float,
    max_tokens: int,
) -> ConversationTrajectory:
    """
    Generate a single teacher-synthetic conversation trajectory.

    The teacher drives the tutor side; SimulatedStudent drives the student side.
    SimulatedStudent uses the full student system prompt (including <SOLVED>
    instructions), detects when the student has solved the problem, and returns
    clean content with thinking already separated. The loop exits early if the
    student emits <SOLVED>.

    History hygiene:
    - tutor_history (dicts with "user"/"assistant" roles) is fed to the teacher
      completer. It only ever contains clean plain-text — no <think> blocks, no
      student simulation instructions.
    - llm_history (LLMConversationMessage with "tutor"/"student" roles) is fed
      to SimulatedStudent so it can track the conversation from the student's POV.
    - Teacher <think> blocks are kept in the saved JSONL (KL training targets).
    - Student <think> blocks are never seen — SimulatedStudent strips them internally.
    """
    messages: List[ConversationMessage] = []

    # Teacher's context: its own Socratic system prompt + the problem as opening user msg.
    tutor_history: List[dict] = list(
        build_tutor_convo_prefix(seed.question, system_prompt=teacher_system_prompt)
    )

    # Student's context: tracked separately as LLMConversationMessage for SimulatedStudent.
    llm_history: List[LLMConversationMessage] = []

    turn = 0

    # First student turn: seed_error seeds the misconception on the opening message.
    # SimulatedStudent returns (cleaned_content, thinking, solved) — content has
    # <SOLVED> stripped, thinking is separated, all <think> tags handled internally.
    student_content, _, solved = await simulated_student.generate_student_turn(
        problem=seed.question,
        history=llm_history,
        seed_error=seed.initial_error,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    messages.append(ConversationMessage(role="student", content=student_content, turn=turn))
    tutor_history.append({"role": "user", "content": student_content})
    llm_history.append(LLMConversationMessage(role="student", content=student_content, turn=turn))

    if solved:
        # Student solved before the tutor said anything — save as-is.
        return _make_trajectory(seed, messages, simulated_student.student_profile)

    for _ in range(num_turns):
        # Teacher generates a tutor response.
        # _for_jsonl_teacher keeps inline <think> tags (KL training targets).
        # _for_history strips them so the student and teacher don't see reasoning traces.
        teacher_response = await teacher_completer(tutor_history)
        teacher_content_full = _for_jsonl_teacher(teacher_response)
        teacher_content_plain = _for_history(teacher_response)
        messages.append(ConversationMessage(role="tutor", content=teacher_content_full, turn=turn))
        tutor_history.append({"role": "assistant", "content": teacher_content_plain})
        llm_history.append(LLMConversationMessage(role="tutor", content=teacher_content_plain, turn=turn))

        # Student responds. seed_error only applies to the first turn.
        turn += 1
        student_content, _, solved = await simulated_student.generate_student_turn(
            problem=seed.question,
            history=llm_history,
            seed_error=None,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        messages.append(ConversationMessage(role="student", content=student_content, turn=turn))
        tutor_history.append({"role": "user", "content": student_content})
        llm_history.append(LLMConversationMessage(role="student", content=student_content, turn=turn))

        if solved:
            break

    return _make_trajectory(seed, messages, simulated_student.student_profile)


def _make_trajectory(
    seed: SeedContext,
    messages: List[ConversationMessage],
    student_profile: str,
) -> ConversationTrajectory:
    return ConversationTrajectory(
        id=f"teacher_synthetic_{seed.id}",
        question=seed.question,
        expected_answer=seed.expected_answer,
        messages=messages,
        source="teacher_synthetic",
        metadata={
            "seed_id": seed.id,
            "student_profile": student_profile,
            "generated_at": datetime.now().isoformat(),
        },
    )


def trajectory_to_jsonl_line(traj: ConversationTrajectory) -> str:
    """Serialize a ConversationTrajectory to a JSONL line."""
    data = {
        "id": traj.id,
        "question": traj.question,
        "expected_answer": traj.expected_answer,
        "messages": [
            {"role": m.role, "content": m.content, "turn": m.turn}
            for m in traj.messages
        ],
        "source": traj.source,
        "metadata": traj.metadata,
    }
    return json.dumps(data, ensure_ascii=False)


async def generate_all_trajectories(
    seeds: List[SeedContext],
    output_file: Path,
    teacher_model: str,
    student_model: str,
    teacher_system_prompt: Optional[str],
    num_turns: int,
    max_tokens: int,
    temperature: float,
    base_url: Optional[str],
    concurrency: int,
) -> None:
    """Generate teacher trajectories for all seeds with bounded concurrency."""
    service_client = tinker.ServiceClient(base_url=base_url)

    # Teacher side: TinkerMessageCompleter (handles "user"/"assistant" history internally)
    teacher_tokenizer = get_tokenizer(teacher_model)
    teacher_renderer_name = get_recommended_renderer_name(teacher_model)
    teacher_renderer = renderers.get_renderer(teacher_renderer_name, tokenizer=teacher_tokenizer)
    teacher_sampling_client = service_client.create_sampling_client(base_model=teacher_model)
    teacher_completer = TinkerMessageCompleter(
        sampling_client=teacher_sampling_client,
        renderer=teacher_renderer,
        max_tokens=max_tokens,
    )

    # Student side: TinkerProvider + SimulatedStudent
    # SimulatedStudent owns the student system prompt (with <SOLVED> instructions),
    # handles <SOLVED> detection, and strips thinking internally.
    # TinkerProvider is shared; a new SimulatedStudent is created per trajectory
    # so each conversation gets a fresh random student profile.
    student_tokenizer = get_tokenizer(student_model)
    student_renderer_name = get_recommended_renderer_name(student_model)
    student_renderer = renderers.get_renderer(student_renderer_name, tokenizer=student_tokenizer)
    student_sampling_client = service_client.create_sampling_client(base_model=student_model)
    student_provider = TinkerProvider(
        sampling_client=student_sampling_client,
        renderer=student_renderer,
        tokenizer=student_tokenizer,
    )

    semaphore = asyncio.Semaphore(concurrency)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    success_count = 0
    error_count = 0

    async def process_seed(seed: SeedContext, idx: int) -> Optional[ConversationTrajectory]:
        async with semaphore:
            try:
                student_profile = get_random_student_profile()
                simulated_student = SimulatedStudent(
                    provider=student_provider,
                    student_profile=student_profile,
                )
                traj = await generate_trajectory(
                    seed=seed,
                    teacher_completer=teacher_completer,
                    simulated_student=simulated_student,
                    num_turns=num_turns,
                    teacher_system_prompt=teacher_system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return traj
            except Exception as e:
                logger.warning(f"Failed to generate trajectory for seed {seed.id}: {e}")
                return None

    tasks = [process_seed(seed, idx) for idx, seed in enumerate(seeds)]

    with open(output_file, "w", encoding="utf-8") as f:
        for coro in asyncio.as_completed(tasks):
            result = await coro
            if result is not None:
                f.write(trajectory_to_jsonl_line(result) + "\n")
                f.flush()
                success_count += 1
                if success_count % 50 == 0:
                    print(f"  Generated {success_count}/{len(seeds)} trajectories...")
            else:
                error_count += 1

    print(f"\nDone: {success_count} trajectories written to {output_file}")
    if error_count:
        print(f"  ({error_count} seeds failed)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate multi-turn teacher trajectories for Phase 2 off-policy training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Input/output
    parser.add_argument(
        "--seeds-file",
        type=Path,
        required=True,
        help="JSONL file with seed problems (same format as MathDial seeds for on-policy training)",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Output JSONL file for generated trajectories",
    )

    # Models
    parser.add_argument(
        "--teacher-model",
        type=str,
        required=True,
        help="Teacher model (plays the tutor role), e.g. Qwen/Qwen3-235B-A22B-Instruct",
    )
    parser.add_argument(
        "--student-model",
        type=str,
        required=True,
        help="Simulated student model, e.g. moonshotai/Kimi-K2-Thinking",
    )

    # Conversation parameters
    parser.add_argument(
        "--num-turns",
        type=int,
        default=3,
        help="Number of complete tutor-student exchanges per trajectory (default: 3)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max tokens per generation turn (default: 512)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for both teacher and student (default: 0.6)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of seeds to process (default: all)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="Max concurrent trajectory generations (default: 20)",
    )

    # Prompt configuration
    parser.add_argument(
        "--teacher-system-prompt",
        type=str,
        default=None,
        help="Teacher system prompt variant name (e.g. 'optimized_v2') or raw string. "
             "Default: load 'optimized_v2' from core/prompts/tutor_system_prompt.json.",
    )
    parser.add_argument(
        "--no-teacher-system-prompt",
        action="store_true",
        default=False,
        help="Disable teacher system prompt (teacher sees minimal default prompt).",
    )
    # Infrastructure
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://tinker.thinkingmachines.dev/services/tinker-prod",
        help="Base URL for Tinker API",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load seeds
    print(f"Loading seeds from {args.seeds_file}...")
    seeds = load_seeds_from_jsonl(args.seeds_file, limit=args.limit)
    print(f"Loaded {len(seeds)} seeds")

    # Resolve teacher system prompt
    if args.no_teacher_system_prompt:
        teacher_system_prompt = None
        print("Teacher system prompt: disabled")
    elif args.teacher_system_prompt is not None:
        try:
            teacher_system_prompt = load_system_prompt(args.teacher_system_prompt)
            print(f"Teacher system prompt: '{args.teacher_system_prompt}' variant ({len(teacher_system_prompt)} chars)")
        except (FileNotFoundError, KeyError):
            teacher_system_prompt = args.teacher_system_prompt
            print(f"Teacher system prompt: raw string ({len(teacher_system_prompt)} chars)")
    else:
        try:
            teacher_system_prompt = load_system_prompt("optimized_v2")
            print(f"Teacher system prompt: 'optimized_v2' ({len(teacher_system_prompt)} chars)")
        except (FileNotFoundError, KeyError):
            teacher_system_prompt = None
            print("Teacher system prompt: disabled (optimized_v2 not found)")

    print(f"\nConfiguration:")
    print(f"  Teacher model:  {args.teacher_model}")
    print(f"  Student model:  {args.student_model} (SimulatedStudent w/ <SOLVED> detection)")
    print(f"  Num turns:      {args.num_turns} (max; exits early if student solves)")
    print(f"  Max tokens:     {args.max_tokens}")
    print(f"  Temperature:    {args.temperature}")
    print(f"  Concurrency:    {args.concurrency}")
    print(f"  Output:         {args.output_file}")
    print(f"\nGenerating {len(seeds)} trajectories...\n")

    asyncio.run(
        generate_all_trajectories(
            seeds=seeds,
            output_file=args.output_file,
            teacher_model=args.teacher_model,
            student_model=args.student_model,
            teacher_system_prompt=teacher_system_prompt,
            num_turns=args.num_turns,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            base_url=args.base_url,
            concurrency=args.concurrency,
        )
    )
