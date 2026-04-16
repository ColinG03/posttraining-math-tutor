"""Detect repetitive tutor responses in LLM judge evaluation results."""

import json
import re
import sys
from collections import Counter
from pathlib import Path


def find_sentence_repetition(text: str, min_repeats: int = 3) -> list[dict]:
    """Split on sentence boundaries and find consecutive repeated sentences/phrases."""
    hits = []
    # Split on newline or common sentence-ending punctuation followed by space
    segments = re.split(r"\n+|\s{2,}", text)
    segments = [s.strip() for s in segments if s.strip() and len(s.strip()) > 10]

    i = 0
    while i < len(segments):
        count = 1
        while i + count < len(segments) and segments[i + count] == segments[i]:
            count += 1
        if count >= min_repeats:
            hits.append({
                "repeated_text": segments[i][:150],
                "count": count,
            })
        i += count

    return hits


def find_phrase_repetition(text: str, min_repeats: int = 3, min_phrase_len: int = 30) -> list[dict]:
    """Find any phrase of min_phrase_len+ chars repeated min_repeats+ times total."""
    hits = []
    # Look for repeated substrings by sliding window on sentence-like chunks
    # Split on ? . ! to get question/sentence units
    sentences = re.split(r"(?<=[.?!])\s+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) >= min_phrase_len]

    counts = Counter(sentences)
    for phrase, count in counts.most_common():
        if count >= min_repeats and len(phrase) >= min_phrase_len:
            hits.append({
                "repeated_text": phrase[:150],
                "count": count,
            })

    return hits


def estimate_repetition_ratio(text: str) -> float:
    """Estimate what fraction of the text is repetitive content.

    Splits into sentences, counts duplicates, and returns the ratio of
    characters in repeated sentences vs total characters.
    """
    sentences = re.split(r"(?<=[.?!])\s+|\n+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if not sentences:
        return 0.0

    counts = Counter(sentences)
    repeated_chars = sum(
        len(s) * (c - 1) for s, c in counts.items() if c > 1
    )
    total_chars = sum(len(s) for s in sentences)
    return repeated_chars / total_chars if total_chars else 0.0


def analyze_results(results_path: str, min_repeats: int = 3) -> dict:
    with open(results_path) as f:
        data = json.load(f)

    results = data.get("results", [])
    flagged = []
    total_tutor_messages = 0

    for conv in results:
        problem_id = conv.get("problem_id", "unknown")
        messages = conv.get("messages", [])

        for msg in messages:
            if msg.get("role") != "tutor":
                continue
            total_tutor_messages += 1
            content = msg.get("content", "")

            all_hits = []
            all_hits.extend(find_sentence_repetition(content, min_repeats))
            all_hits.extend(find_phrase_repetition(content, min_repeats))

            rep_ratio = estimate_repetition_ratio(content)

            if all_hits or rep_ratio > 0.4:
                seen_texts = set()
                deduped = []
                for h in all_hits:
                    key = h["repeated_text"][:60]
                    if key not in seen_texts:
                        seen_texts.add(key)
                        deduped.append(h)

                max_count = max((h["count"] for h in deduped), default=0)
                severity = (
                    "severe" if max_count >= 20 or rep_ratio > 0.7
                    else "moderate" if max_count >= 5 or rep_ratio > 0.4
                    else "mild"
                )

                flagged.append({
                    "problem_id": problem_id,
                    "turn": msg.get("turn"),
                    "severity": severity,
                    "repetition_ratio": round(rep_ratio, 3),
                    "max_repeat_count": max_count,
                    "repetitions": deduped,
                    "content_preview": content[:250],
                    "content_length": len(content),
                })

    severity_counts = Counter(f["severity"] for f in flagged)
    conversations_affected = len({f["problem_id"] for f in flagged})

    summary = {
        "results_file": str(results_path),
        "total_conversations": len(results),
        "total_tutor_messages": total_tutor_messages,
        "messages_with_repetition": len(flagged),
        "repetition_rate": f"{len(flagged) / total_tutor_messages * 100:.1f}%" if total_tutor_messages else "N/A",
        "conversations_affected": conversations_affected,
        "conversations_affected_pct": f"{conversations_affected / len(results) * 100:.1f}%" if results else "N/A",
        "severity_breakdown": dict(severity_counts),
        "flagged_messages": sorted(flagged, key=lambda x: -x["max_repeat_count"]),
    }
    return summary


def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python detect_repetition.py <results.json> [min_repeats]")
        sys.exit(1)

    results_path = sys.argv[1]
    min_repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    summary = analyze_results(results_path, min_repeats)

    print(f"\n{'='*70}")
    print(f"REPETITION ANALYSIS: {Path(results_path).parent.name}")
    print(f"{'='*70}")
    print(f"Total conversations:          {summary['total_conversations']}")
    print(f"Total tutor messages:         {summary['total_tutor_messages']}")
    print(f"Messages with repetition:     {summary['messages_with_repetition']}")
    print(f"Repetition rate (messages):   {summary['repetition_rate']}")
    print(f"Conversations affected:       {summary['conversations_affected']} ({summary['conversations_affected_pct']})")
    print(f"Severity breakdown:           {summary['severity_breakdown']}")
    print(f"{'='*70}\n")

    for severity in ["severe", "moderate", "mild"]:
        msgs = [f for f in summary["flagged_messages"] if f["severity"] == severity]
        if not msgs:
            continue
        print(f"\n--- {severity.upper()} ({len(msgs)} messages) ---\n")
        for flag in msgs[:15]:
            print(f"  Problem: {flag['problem_id'][:60]}")
            print(f"  Turn: {flag['turn']} | Rep ratio: {flag['repetition_ratio']} | Max repeat: {flag['max_repeat_count']}x | Content len: {flag['content_length']}")
            for rep in flag["repetitions"][:3]:
                print(f"    -> {rep['count']}x: \"{rep['repeated_text'][:100]}\"")
            print()
        if len(msgs) > 15:
            print(f"  ... and {len(msgs) - 15} more {severity} messages.\n")

    json.dump(summary, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
