#!/usr/bin/env python3
"""
Debug script: Find MathDial rows that parse to teacher-only (no student messages).

Run from packages/data: uv run python scripts/debug_mathdial_teacher_only.py
"""

import sys
from pathlib import Path

script_dir = Path(__file__).resolve().parent
packages_dir = script_dir.parent.parent
if str(packages_dir) not in sys.path:
    sys.path.insert(0, str(packages_dir))

from datasets import load_dataset

# Reuse parser from process_mathdial
from data.scripts.process_mathdial_offpolicy import parse_mathdial_conversation


def main():
    print("Loading MathDial from HuggingFace...")
    ds = load_dataset("eth-nlped/mathdial")
    train = ds["train"].to_list()
    test = ds["test"].to_list()
    all_rows = [("train", i, r) for i, r in enumerate(train)] + [
        ("test", i, r) for i, r in enumerate(test)
    ]
    print(f"Total rows: {len(all_rows)}")

    teacher_only = []
    for split, idx, row in all_rows:
        conv = (row.get("conversation") or "").strip()
        if not conv:
            continue
        messages = parse_mathdial_conversation(conv)
        roles = {m.role for m in messages}
        if "tutor" in roles and "student" not in roles:
            teacher_only.append((split, idx, row, conv, messages))

    print(f"\nTeacher-only rows (no student messages): {len(teacher_only)}")

    if not teacher_only:
        print("None found.")
        return

    # Show first 5 examples
    print("\n" + "=" * 80)
    print("EXAMPLES (first 5)")
    print("=" * 80)
    for i, (split, idx, row, conv_str, messages) in enumerate(teacher_only[:5]):
        print(f"\n--- Example {i + 1}: {split} [{idx}] qid={row.get('qid')} ---")
        print(f"Question (first 80 chars): {row.get('question', '')[:80]}...")
        print(f"\nRaw conversation (first 500 chars):")
        print(repr(conv_str[:500]))
        print(f"\nParsed messages: {len(messages)}")
        for j, m in enumerate(messages[:5]):
            print(f"  [{j}] {m.role}: {m.content[:60]}...")
        if len(messages) > 5:
            print(f"  ... and {len(messages) - 5} more")
        print()

    # Check for format patterns in teacher-only rows
    print("=" * 80)
    print("FORMAT ANALYSIS")
    print("=" * 80)
    has_student_lower = sum(1 for _, _, _, c, _ in teacher_only if "student:" in c.lower())
    has_student_exact = sum(1 for _, _, _, c, _ in teacher_only if "Student:" in c)
    print(f"Rows containing 'student:' (case-insensitive): {has_student_lower}")
    print(f"Rows containing 'Student:' (exact): {has_student_exact}")
    if has_student_lower > has_student_exact:
        print("  -> Some may use lowercase 'student:' - case-insensitive parse should fix")
    if has_student_lower == 0:
        print("  -> No 'student' prefix at all - likely data format issue or single-turn")


if __name__ == "__main__":
    main()
