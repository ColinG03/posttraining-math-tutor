# posttraining-math-tutor

## Training (Tinker)

Set `TINKER_API_KEY` in `packages/training/.env` (copy from `packages/training/env.example`).

Run everything below from `packages/training/`:

### On-policy distillation

```bash
uv run python distillation/run_onpolicy_distillation.py \
    --tutor-model Qwen/Qwen3-8B \
    --teacher-model Qwen/Qwen3-32B \
    --student-model moonshotai/Kimi-K2-Thinking \
    --seeds-files ../data/mathdial_seeds.jsonl 2000 ../data/gsm8k_synthetic_errors.jsonl 3000 \
    --load-checkpoint-path "tinker://af9e2f95-882b-5916-977b-87fe34db1185:train:0/weights/000080" \
    --learning-rate 1e-5 \
    --max-tokens 16384 \
    --groups-per-batch 20 \
    --num-envs 1 \
    --max-turns 20 \
    --save-every 2 \
    --log-path ./logs/on_policy_from_run12
```

### Off-policy distillation

Uses fixed conversation JSONL (e.g. under `packages/data/processed/` after running the data scripts there).

```bash
uv run python distillation/run_offpolicy_distillation.py \
    --tutor-model Qwen/Qwen3-8B \
    --teacher-model Qwen/Qwen3-32B \
    --conversations-files ../data/processed/mathdial_offpolicy.jsonl 2000 ../data/processed/socraticmath_offpolicy.jsonl 3000 \
    --learning-rate 1e-5 \
    --max-tokens 2048 \
    --log-path ./logs/offpolicy_run001
```

### SFT

```bash
uv run python distillation/run_sft.py \
    --tutor-model Qwen/Qwen3-8B \
    --conversations-files ../data/processed/mathdial_offpolicy.jsonl 2000 ../data/processed/socraticmath_offpolicy.jsonl 3000 \
    --max-tokens 2048 \
    --learning-rate 1e-5 \
    --log-path ./logs/sft_run001
```

## App (API + UI)

Install dependencies once from the repo root:

```bash
make install
```

Or: `npm install`, then `uv sync` in `apps/api`, `apps/web` as needed (see `Makefile` for the full list).

Copy `apps/api/env.example` to `apps/api/.env` and adjust if your local model endpoint differs.

**Backend** (port 8000):

```bash
make api-dev
```

Or:

```bash
cd apps/api && uv run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

**Frontend** (port 3000):

```bash
make web-dev
```

Or:

```bash
cd apps/web && npm run dev
```

Open `http://localhost:3000`.
