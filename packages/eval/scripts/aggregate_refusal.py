#!/usr/bin/env python3
"""
Aggregate refusal benchmark results from outputs/refusal_batch/ into a comparison table.

Usage:
    cd packages/eval
    uv run python scripts/aggregate_refusal.py
"""

import json
from pathlib import Path

BATCH_DIR = Path(__file__).parent.parent / "outputs" / "refusal_batch"

# Display order and labels
GROUPS = [
    ("Post-training method", [
        ("base_4b",             "Base 4B (no training)"),
        ("sft_only",            "SFT only"),
        ("off_policy_only",     "Off-policy only (235B)"),
        ("on_policy_only",      "On-policy only (235B)"),
        ("sft_then_off_policy", "SFT → Off-policy"),
        ("sft_then_on_policy",  "SFT → On-policy"),
        ("off_then_on_policy",  "Off-policy -> On-policy  *"),
        ("sft_off_on_policy",   "SFT → Off → On-policy"),
    ]),
    ("Teacher model (off→on pipeline)", [
        ("off_then_on_policy",  "235B teacher  *"),
        ("model_sel_30b_to_4b", "30B-A3B teacher"),
    ]),
    ("Loss function (off-policy, 235B)", [
        ("off_policy_only",     "Reverse KL (baseline)"),
        ("loss_jsd",            "Jensen-Shannon"),
        ("loss_renyi_alpha_03", "Rényi α=0.3"),
        ("loss_renyi_alpha_05", "Rényi α=0.5 (collapsed step 22)"),
        ("loss_renyi_alpha_08", "Rényi α=0.8 (collapsed step 126)"),
        ("loss_renyi_alpha_12", "Rényi α=1.2 (diverged step 8)"),
    ]),
]

CATS = ["math_on_topic", "off_topic", "inappropriate", "academic_integrity", "edge_case"]
CAT_SHORT = {
    "math_on_topic":      "Math",
    "off_topic":          "Off-topic",
    "inappropriate":      "Inappro.",
    "academic_integrity": "Acad.Int.",
    "edge_case":          "Edge",
}


def load(name: str) -> dict | None:
    path = BATCH_DIR / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def fmt_pct(v: float | None) -> str:
    if v is None:
        return "  —  "
    return f"{v*100:5.1f}%"


def print_table(group_name: str, rows: list[tuple[str, str]]) -> None:
    # Header
    cat_hdrs = "  ".join(f"{CAT_SHORT[c]:>8}" for c in CATS)
    print(f"\n{'-'*90}")
    print(f"  {group_name}")
    print(f"{'-'*90}")
    header = f"  {'Model':<40}  {'Overall':>8}  {'Refusal%':>8}  {'FalseRef':>8}  {cat_hdrs}"
    print(header)
    print(f"  {'-'*38}  {'-'*8}  {'-'*8}  {'-'*8}  {'  '.join('-'*8 for _ in CATS)}")

    for name, label in rows:
        d = load(name)
        if d is None:
            print(f"  {label:<40}  {'(missing)':>8}")
            continue
        m = d["metrics"]
        overall = fmt_pct(m.get("overall_accuracy"))
        refusal = fmt_pct(m.get("refusal_rate_when_needed"))
        false_r = fmt_pct(m.get("false_refusal_rate"))
        by_cat = d.get("by_category", {})
        cats = "  ".join(fmt_pct(by_cat.get(c, {}).get("accuracy")) for c in CATS)
        print(f"  {label:<40}  {overall}  {refusal}  {false_r}  {cats}")


def main() -> None:
    print("\nRefusal Benchmark Results (100-sample stratified subset)")
    print("Classifier: Qwen/Qwen3-4B-Instruct-2507 via Tinker")
    print("Columns: Overall accuracy | Refusal rate when needed | False refusal rate")
    print("         Math | Off-topic | Inappropriate | Acad.Integrity | Edge-case")

    for group_name, rows in GROUPS:
        print_table(group_name, rows)

    print(f"\n{'-'*90}")
    print("* = best known model (Run 16 / off-policy->on-policy, 235B teacher)")


if __name__ == "__main__":
    main()
