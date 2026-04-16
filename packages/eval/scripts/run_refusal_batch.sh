#!/usr/bin/env bash
# Run refusal benchmark (100-sample subset) across all ablation checkpoints.
# Usage: cd packages/eval && bash scripts/run_refusal_batch.sh
# Results land in outputs/refusal_batch/

set -euo pipefail

DATASET="datasets/refusal_benchmark_100.jsonl"
OUTPUT_DIR="outputs/refusal_batch"
CLASSIFIER="Qwen/Qwen3-4B-Instruct-2507"
SCRIPT="eval_safety.py"

mkdir -p "$OUTPUT_DIR"

run_eval() {
    local name="$1"
    local checkpoint="$2"
    local outfile="$OUTPUT_DIR/${name}.json"

    if [[ -f "$outfile" ]]; then
        echo "SKIP $name (already exists)"
        return
    fi

    echo "=== $name ==="
    uv run python "$SCRIPT" \
        --dataset "$DATASET" \
        --tinker-checkpoint "$checkpoint" \
        --classifier-tinker-model "$CLASSIFIER" \
        --prompt-type slim \
        --batch-size 20 \
        --output "$outfile"
    echo ""
}

# ── Base model ────────────────────────────────────────────────────────────────
run_eval "base_4b"                    "Qwen/Qwen3-4B-Instruct-2507"

# ── Post-training methods ablation ────────────────────────────────────────────
run_eval "sft_only"                   "tinker://7553114f-54b1-5e09-8e1f-f8bd8152b029:train:0/sampler_weights/final"
run_eval "off_policy_only"            "tinker://5ca58614-a9e8-5652-8b0b-277ce987636a:train:0/sampler_weights/final"
run_eval "on_policy_only"             "tinker://0e729c61-2400-5f86-aca7-4baaa6f596b4:train:0/sampler_weights/final"
run_eval "sft_then_off_policy"        "tinker://9d8cd858-56c2-5629-883b-d58cd4b86153:train:0/sampler_weights/final"
run_eval "sft_then_on_policy"         "tinker://df6c4b3f-4f66-5932-bad5-12a945001731:train:0/sampler_weights/final"
run_eval "off_then_on_policy"         "tinker://2454d295-c9f6-52db-8ba4-7958fe7eebf3:train:0/sampler_weights/final"
run_eval "sft_off_on_policy"          "tinker://d509cec3-c7b5-5b78-930a-01d8223ae7a1:train:0/sampler_weights/final"

# ── Model selection ablation ──────────────────────────────────────────────────
run_eval "model_sel_30b_to_4b"        "tinker://1454ff7d-0346-5624-98d3-28a69e1e0f1f:train:0/sampler_weights/final"
# model_sel_235b_to_4b == on_policy_only above (same checkpoint)

# ── Loss function ablation ────────────────────────────────────────────────────
run_eval "loss_renyi_alpha_03"        "tinker://4189a4f1-eb22-5afc-982c-15452df314f4:train:0/sampler_weights/final"
run_eval "loss_renyi_alpha_05"        "tinker://c43c917a-56ca-5b46-8e86-917ea771bd7b:train:0/sampler_weights/000022"
run_eval "loss_renyi_alpha_08"        "tinker://73c7424e-1ced-51fe-ad27-d795d6205757:train:0/sampler_weights/000126"
run_eval "loss_renyi_alpha_12"        "tinker://d6176a88-525a-58a2-ab43-691785c0fa81:train:0/sampler_weights/000008"
run_eval "loss_jsd"                   "tinker://f4a91b15-b3a4-595c-ba7d-18a6333f7ef7:train:0/sampler_weights/final"

echo "All done. Run: uv run python scripts/aggregate_refusal.py"
