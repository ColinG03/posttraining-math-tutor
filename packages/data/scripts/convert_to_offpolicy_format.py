#!/usr/bin/env python3
"""
Convert processed MathDial and SocraticMATH files to unified off-policy format.

This script validates and combines processed conversation trajectories from
multiple sources into a single unified JSONL file ready for off-policy distillation.

Usage:
    uv run python scripts/convert_to_offpolicy_format.py \
        --input mathdial_offpolicy.jsonl socraticmath_offpolicy.jsonl \
        --output unified_offpolicy.jsonl
    
    uv run python scripts/convert_to_offpolicy_format.py \
        --input mathdial_offpolicy.jsonl \
        --output unified_offpolicy.jsonl \
        --validate-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

# Add packages directory to path for imports
script_dir = Path(__file__).resolve().parent
packages_dir = script_dir.parent.parent
if str(packages_dir) not in sys.path:
    sys.path.insert(0, str(packages_dir))

from data.offpolicy_types import (
    ConversationTrajectory,
    ConversationMessage,
    validate_trajectory_schema,
)
from data.offpolicy_config import (
    MATHDIAL_OFFPOLICY,
    SOCRATICMATH_OFFPOLICY,
    UNIFIED_OFFPOLICY,
    ensure_processed_dir,
)


def validate_trajectory(traj: ConversationTrajectory) -> tuple[bool, Optional[str]]:
    """
    Validate a ConversationTrajectory using strict Pydantic schema.
    Returns (is_valid, error_message).
    """
    from pydantic import ValidationError

    try:
        validate_trajectory_schema(traj)
        return True, None
    except ValidationError as e:
        errs = e.errors()
        first = errs[0] if errs else {}
        loc = ".".join(str(x) for x in first.get("loc", []))
        msg = first.get("msg", str(e))
        return False, f"{loc}: {msg}"


def load_trajectory_from_dict(data: dict) -> ConversationTrajectory:
    """
    Load ConversationTrajectory from dictionary.
    
    Args:
        data: Dictionary with trajectory data
        
    Returns:
        ConversationTrajectory object
    """
    messages = [
        ConversationMessage(
            role=msg_data["role"],
            content=msg_data["content"],
            turn=msg_data["turn"],
        )
        for msg_data in data.get("messages", [])
    ]
    
    return ConversationTrajectory(
        id=data["id"],
        question=data["question"],
        expected_answer=data.get("expected_answer", ""),
        messages=messages,
        source=data.get("source", ""),
        metadata=data.get("metadata", {}),
    )


def load_trajectories_from_jsonl(file_path: Path) -> List[ConversationTrajectory]:
    """
    Load trajectories from JSONL file.
    
    Args:
        file_path: Path to JSONL file
        
    Returns:
        List of ConversationTrajectory objects
    """
    trajectories = []
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                traj = load_trajectory_from_dict(data)
                trajectories.append(traj)
            except json.JSONDecodeError as e:
                print(f"⚠️  Warning: Failed to parse line {line_num} in {file_path}: {e}")
                continue
            except KeyError as e:
                print(f"⚠️  Warning: Missing required field at line {line_num} in {file_path}: {e}")
                continue
    
    return trajectories


def convert_and_validate(
    input_files: List[Path],
    output_file: Optional[Path] = None,
    validate_only: bool = False,
) -> tuple[List[ConversationTrajectory], List[ConversationTrajectory]]:
    """
    Load, validate, and optionally write unified trajectories.
    
    Args:
        input_files: List of input JSONL files
        output_file: Output file path (None if validate_only)
        validate_only: If True, only validate without writing
        
    Returns:
        Tuple of (valid_trajectories, invalid_trajectories)
    """
    all_trajectories = []
    
    # Load from all input files
    for input_file in input_files:
        if not input_file.exists():
            print(f"❌ Error: Input file not found: {input_file}")
            sys.exit(1)
        
        print(f"📂 Loading {input_file.name}...")
        trajectories = load_trajectories_from_jsonl(input_file)
        print(f"   Loaded {len(trajectories)} trajectories")
        all_trajectories.extend(trajectories)
    
    print(f"\n📊 Total trajectories loaded: {len(all_trajectories)}")
    
    # Validate trajectories
    print("\n🔍 Validating trajectories...")
    valid_trajectories = []
    invalid_trajectories = []
    
    for traj in all_trajectories:
        is_valid, error = validate_trajectory(traj)
        if is_valid:
            valid_trajectories.append(traj)
        else:
            invalid_trajectories.append((traj, error))
            print(f"   ⚠️  Invalid trajectory {traj.id}: {error}")
    
    print(f"\n✅ Valid: {len(valid_trajectories)}")
    print(f"❌ Invalid: {len(invalid_trajectories)}")
    
    # Write output if not validate-only
    if not validate_only and output_file:
        print(f"\n💾 Writing to {output_file}...")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, "w", encoding="utf-8") as f:
            for traj in valid_trajectories:
                traj_dict = {
                    "id": traj.id,
                    "question": traj.question,
                    "expected_answer": traj.expected_answer,
                    "messages": [
                        {
                            "role": msg.role,
                            "content": msg.content,
                            "turn": msg.turn,
                        }
                        for msg in traj.messages
                    ],
                    "source": traj.source,
                    "metadata": traj.metadata,
                }
                f.write(json.dumps(traj_dict, ensure_ascii=False) + "\n")
        
        print(f"✅ Wrote {len(valid_trajectories)} valid trajectories to {output_file}")
    
    return valid_trajectories, invalid_trajectories


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert processed datasets to unified off-policy format"
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        type=Path,
        default=None,
        help=f"Input files (default: {MATHDIAL_OFFPOLICY} {SOCRATICMATH_OFFPOLICY})",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help=f"Output path (default: {UNIFIED_OFFPOLICY})",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate trajectories without writing output",
    )
    args = parser.parse_args()

    default_inputs = [f for f in [MATHDIAL_OFFPOLICY, SOCRATICMATH_OFFPOLICY] if f.exists()]
    input_files = args.input or default_inputs
    output_file = args.output or UNIFIED_OFFPOLICY

    if not input_files:
        parser.error(
            f"No input files found. Process datasets first:\n"
            f"  uv run python scripts/process_mathdial_offpolicy.py\n"
            f"  uv run python scripts/process_socraticmath_offpolicy.py\n"
            f"Or specify --input explicitly."
        )

    if not args.validate_only and not output_file:
        parser.error("--output is required unless --validate-only is set")

    ensure_processed_dir()
    
    convert_and_validate(
        input_files=input_files,
        output_file=output_file,
        validate_only=args.validate_only,
    )


if __name__ == "__main__":
    main()
