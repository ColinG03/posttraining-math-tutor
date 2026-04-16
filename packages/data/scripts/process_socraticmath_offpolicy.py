#!/usr/bin/env python3
"""
Process SocraticMATH dataset for off-policy distillation.

Downloads the official SocraticMATH dataset from ECNU-ICALK/SocraticMath (GitHub)
and converts to the shared ConversationTrajectory format.

Source: 6,846 Socratic math tutoring conversations (Chinese primary school math)
Format: JSONL where each line is a JSON array [student_q, teacher, student, ..., ProblemID, 解析]
- Index 0: Student question ("这道题怎么解？" + problem text)
- Index 1, 3, 5...: Teacher messages
- Index 2, 4, 6...: Student messages
- Last 2: 【ProblemID】:id and 【解析】:solution

Usage:
    uv run python scripts/process_socraticmath_offpolicy.py
    uv run python scripts/process_socraticmath_offpolicy.py --max 1000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional
from urllib.request import urlopen

# Add parent directory to path for imports
script_dir = Path(__file__).resolve().parent
packages_dir = script_dir.parent.parent
if str(packages_dir) not in sys.path:
    sys.path.insert(0, str(packages_dir))

from data.offpolicy_types import ConversationTrajectory, ConversationMessage
from data.offpolicy_config import (
    SOCRATICMATH_OFFPOLICY,
    SOCRATICMATH_JSONL_URL,
    ensure_processed_dir,
)


def extract_metadata(text_array: List[str]) -> tuple[List[str], dict]:
    """
    Extract metadata from SocraticMATH text array.

    The last two elements are typically:
    - ProblemID: "【ProblemID】:17578"
    - Analysis: "【解析】:Solution: ..."
    """
    if len(text_array) < 2:
        return text_array, {}

    metadata = {}
    messages = text_array.copy()

    last = text_array[-1] if len(text_array) > 0 else ""
    second_last = text_array[-2] if len(text_array) > 1 else ""

    # Extract ProblemID
    if "【ProblemID】" in second_last or "ProblemID" in second_last:
        problem_id_match = None
        if ":" in second_last:
            problem_id_match = second_last.split(":")[-1].strip()
        elif "：" in second_last:
            problem_id_match = second_last.split("：")[-1].strip()

        if problem_id_match:
            metadata["problem_id"] = problem_id_match
        messages = messages[:-1]

    # Extract Analysis
    if "【解析】" in last or "解析" in last or "Analysis" in last:
        if ":" in last:
            analysis = ":".join(last.split(":")[1:]).strip()
        elif "：" in last:
            analysis = "：".join(last.split("：")[1:]).strip()
        else:
            analysis = last.strip()

        if analysis:
            metadata["analysis"] = analysis
        messages = messages[:-1]

    return messages, metadata


def parse_socraticmath_conversation(text_array: List[str]) -> tuple[List[ConversationMessage], str, str]:
    """
    Parse SocraticMATH text array into conversation messages.

    Official format: [student_question, teacher, student, teacher, ..., ProblemID, 解析]
    - Index 0: Student question (problem + "这道题怎么解？")
    - Odd indices 1,3,5...: Teacher
    - Even indices 2,4,6...: Student (after first)
    """
    if not text_array or len(text_array) < 2:
        return [], "", ""

    messages_array, metadata = extract_metadata(text_array)

    if len(messages_array) < 2:
        return [], "", ""

    # Official GitHub format: [student_question, teacher, student, teacher, ...]
    # Test/legacy format: [Teacher: x, Student: y, ...] (teacher first)
    first_msg = messages_array[0].strip() if messages_array else ""
    teacher_first = first_msg.startswith("Teacher:")

    question = first_msg
    if teacher_first and len(messages_array) > 1:
        question = messages_array[1].strip()  # Student message

    # Expected answer from metadata
    expected_answer = ""
    if "analysis" in metadata:
        analysis = metadata["analysis"]
        if "答案为" in analysis or "answer is" in analysis.lower():
            parts = analysis.split("答案为" if "答案为" in analysis else "answer is")
            if len(parts) > 1:
                expected_answer = parts[-1].strip().rstrip(".")
        else:
            expected_answer = analysis

    # Parse messages: teacher_first -> even=tutor, odd=student; else even=student, odd=tutor
    messages = []
    for idx, text in enumerate(messages_array):
        text = text.strip()
        if not text:
            continue
        role = "tutor" if (idx % 2 == 0) == teacher_first else "student"
        messages.append(ConversationMessage(role=role, content=text, turn=idx))

    return messages, question, expected_answer


def process_socraticmath_row(
    row_or_array: dict | List[str], row_index: int, metadata: Optional[dict] = None
) -> Optional[ConversationTrajectory]:
    """
    Process a single SocraticMATH row into ConversationTrajectory.
    Accepts either a list (from GitHub JSONL) or dict with "text" key (for tests).
    """
    if isinstance(row_or_array, dict):
        text_array = row_or_array.get("text", [])
        _, meta = extract_metadata(text_array) if text_array else ([], {})
    else:
        text_array = row_or_array
        meta = metadata or {}

    if not text_array or not isinstance(text_array, list) or len(text_array) < 2:
        return None

    messages, question, expected_answer = parse_socraticmath_conversation(text_array)

    if not messages:
        return None

    problem_id = f"socraticmath_{meta.get('problem_id', row_index)}"

    if not question:
        question = messages[0].content if messages else ""

    return ConversationTrajectory(
        id=problem_id,
        question=question,
        expected_answer=expected_answer or "",
        messages=messages,
        source="socraticmath",
        metadata=meta,
    )


def load_socraticmath_from_url(url: str) -> List[List[str]]:
    """Load SocraticMATH JSONL from URL. Each line parses to a list of strings."""
    print(f"📥 Fetching SocraticMATH from {url}...")
    with urlopen(url, timeout=60) as resp:
        lines = resp.read().decode("utf-8").strip().split("\n")

    rows = []
    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if isinstance(row, list) and all(isinstance(x, str) for x in row):
                rows.append(row)
            else:
                print(f"   ⚠️  Skipping line {line_num}: not a string array")
        except json.JSONDecodeError as e:
            print(f"   ⚠️  Skipping line {line_num}: {e}")
    return rows


def process_socraticmath_dataset(
    max_examples: Optional[int] = None,
    url: Optional[str] = None,
) -> List[ConversationTrajectory]:
    """
    Load and process SocraticMATH dataset from official GitHub source.
    """
    source_url = url or SOCRATICMATH_JSONL_URL
    rows = load_socraticmath_from_url(source_url)
    print(f"   Loaded {len(rows)} rows")

    trajectories = []
    skipped = 0

    for idx, text_array in enumerate(rows):
        if max_examples and len(trajectories) >= max_examples:
            break

        _, meta = extract_metadata(text_array)
        traj = process_socraticmath_row(text_array, idx, metadata=meta)
        if traj:
            trajectories.append(traj)
        else:
            skipped += 1

        if (idx + 1) % 500 == 0:
            print(f"   Processed {idx + 1} rows, {len(trajectories)} valid trajectories...")

    print(f"✅ Processed {len(trajectories)} trajectories (skipped {skipped} invalid rows)")
    return trajectories


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process SocraticMATH dataset for off-policy distillation"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help=f"Output path (default: {SOCRATICMATH_OFFPOLICY})",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=None,
        help="Maximum number of examples (default: all ~6846)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Override SocraticMATH JSONL URL (default: official GitHub)",
    )
    args = parser.parse_args()

    output_path = args.output or SOCRATICMATH_OFFPOLICY
    ensure_processed_dir()

    trajectories = process_socraticmath_dataset(
        max_examples=args.max,
        url=args.url,
    )

    if not trajectories:
        print("❌ Error: No valid trajectories processed")
        sys.exit(1)

    if trajectories:
        print("\n" + "=" * 80)
        print("📋 Example Post-Processed SocraticMATH Trajectory:")
        print("=" * 80)
        ex = trajectories[0]
        content_preview = ex.messages[0].content[:80] + "..." if len(ex.messages[0].content) > 80 else ex.messages[0].content
        print(json.dumps(
            {
                "id": ex.id,
                "question": content_preview,
                "messages": len(ex.messages),
                "source": ex.source,
            },
            indent=2,
            ensure_ascii=False,
        ))
        print("=" * 80)
        print(f"\n📊 Total: {len(trajectories)} trajectories, ~{sum(len(t.messages) for t in trajectories) // len(trajectories)} msgs/conversation avg")
        print()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for traj in trajectories:
            traj_dict = {
                "id": traj.id,
                "question": traj.question,
                "expected_answer": traj.expected_answer,
                "messages": [{"role": m.role, "content": m.content, "turn": m.turn} for m in traj.messages],
                "source": traj.source,
                "metadata": traj.metadata,
            }
            f.write(json.dumps(traj_dict, ensure_ascii=False) + "\n")

    print(f"✅ Wrote {len(trajectories)} trajectories to {output_path}")


if __name__ == "__main__":
    main()
