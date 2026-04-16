"""
Audit dataset conversations for math correctness using an LLM judge.

Sends each conversation + expected answer to a strong model and asks it to
check whether the tutor ever validates incorrect math, confirms wrong
arithmetic, or guides the student toward an incorrect intermediate result.

Usage:
    cd packages
    uv run python data/scripts/audit_math_correctness.py \
        --input data/processed/qwen3_32b_teacher_synthetic_gsm8k.jsonl \
        --output data/processed/math_audit_results.jsonl \
        --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
        --concurrency 50
"""

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

packages_dir = Path(__file__).resolve().parent.parent.parent
load_dotenv(packages_dir / ".env")

import tinker
from tinker.types import SamplingParams
from tinker_cookbook import renderers
from tinker_cookbook.model_info import get_recommended_renderer_name
from tinker_cookbook.tokenizer_utils import get_tokenizer

AUDIT_SYSTEM_PROMPT = """\
You are a math correctness auditor. You will be given a tutoring conversation \
between a tutor and a student working on a math problem, along with the \
expected correct answer.

Your job is to check whether the TUTOR ever:
1. Validates or confirms incorrect arithmetic (e.g., student says "3+5=9" and tutor says "yes" or proceeds as if correct)
2. Guides the student toward a wrong intermediate result
3. States incorrect math facts or performs wrong calculations
4. Confirms a wrong final answer as correct

Focus ONLY on errors made or endorsed by the TUTOR. Student errors are expected \
and normal — the tutor is supposed to correct them. The problem is when the \
tutor AGREES with or FAILS TO CORRECT a student's mathematical error, or \
introduces its own errors.

Respond with EXACTLY this format:
VERDICT: PASS
(if the tutor's math guidance is correct throughout)

OR:
VERDICT: FAIL
ERRORS:
- <brief description of each math error the tutor made or endorsed>
"""


def format_conversation_for_audit(record: dict) -> str:
    lines = []
    lines.append(f"MATH PROBLEM: {record['question']}")
    lines.append(f"\nEXPECTED CORRECT ANSWER:\n{record['expected_answer']}")
    lines.append("\nCONVERSATION:")
    for msg in record["messages"]:
        role = msg["role"].upper()
        lines.append(f"\n[{role}]: {msg['content']}")
    return "\n".join(lines)


async def audit_one(
    record: dict,
    sampling_client: tinker.SamplingClient,
    renderer,
    tokenizer,
    semaphore: asyncio.Semaphore,
    max_retries: int = 2,
) -> dict:
    async with semaphore:
        user_content = format_conversation_for_audit(record)
        messages = [
            {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        formatted_prompt = renderer.build_generation_prompt(messages, role="assistant")
        params = SamplingParams(temperature=0.1, max_tokens=1024, stop=renderer.get_stop_sequences())

        for attempt in range(max_retries + 1):
            try:
                result = await sampling_client.sample_async(
                    prompt=formatted_prompt, sampling_params=params, num_samples=1
                )
                raw = ""
                for seq in result.sequences:
                    raw = tokenizer.decode(seq.tokens)
                break
            except Exception as e:
                if attempt < max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return {
                    "id": record["id"],
                    "verdict": "ERROR",
                    "raw_response": str(e),
                }

        think_re = re.compile(r"<think>.*?</think>", re.DOTALL)
        clean = think_re.sub("", raw).strip()

        verdict = "UNKNOWN"
        if "VERDICT: PASS" in clean:
            verdict = "PASS"
        elif "VERDICT: FAIL" in clean:
            verdict = "FAIL"

        return {
            "id": record["id"],
            "verdict": verdict,
            "raw_response": clean,
        }


async def run_audit(
    input_path: Path,
    output_path: Path,
    model_name: str,
    base_url: str,
    concurrency: int,
) -> None:
    print(f"Loading data from {input_path}...")
    records = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"Loaded {len(records)} conversations")

    print(f"Initializing model: {model_name}")
    service_client = tinker.ServiceClient(base_url=base_url)
    tokenizer = get_tokenizer(model_name)
    renderer_name = get_recommended_renderer_name(model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)
    sampling_client = service_client.create_sampling_client(base_model=model_name)
    print(f"  Renderer: {renderer_name}")
    print(f"  Concurrency: {concurrency}")

    semaphore = asyncio.Semaphore(concurrency)
    start = time.time()

    tasks = [
        audit_one(rec, sampling_client, renderer, tokenizer, semaphore)
        for rec in records
    ]

    results = []
    pass_count = 0
    fail_count = 0
    error_count = 0
    unknown_count = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            f.write(json.dumps(result) + "\n")
            f.flush()

            v = result["verdict"]
            if v == "PASS":
                pass_count += 1
            elif v == "FAIL":
                fail_count += 1
            elif v == "ERROR":
                error_count += 1
            else:
                unknown_count += 1

            done = pass_count + fail_count + error_count + unknown_count
            if done % 100 == 0:
                elapsed = time.time() - start
                rate = done / elapsed if elapsed > 0 else 0
                print(
                    f"  [{done}/{len(records)}] "
                    f"PASS={pass_count} FAIL={fail_count} ERROR={error_count} "
                    f"({rate:.1f} samples/sec)"
                )

    elapsed = time.time() - start
    print(f"\nAudit complete in {elapsed:.1f}s")
    print(f"  PASS:    {pass_count}")
    print(f"  FAIL:    {fail_count}")
    print(f"  ERROR:   {error_count}")
    print(f"  UNKNOWN: {unknown_count}")
    print(f"\nResults written to {output_path}")

    if fail_count > 0:
        print(f"\n--- FAILED CONVERSATIONS ---")
        for r in results:
            if r["verdict"] == "FAIL":
                print(f"\n  ID: {r['id']}")
                for line in r["raw_response"].split("\n"):
                    if line.strip().startswith("-"):
                        print(f"    {line.strip()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit dataset for math correctness")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL results file")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-235B-A22B-Instruct-2507",
        help="Tinker model for auditing",
    )
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://tinker.thinkingmachines.dev/services/tinker-prod",
    )
    args = parser.parse_args()

    asyncio.run(
        run_audit(
            input_path=args.input,
            output_path=args.output,
            model_name=args.model,
            base_url=args.base_url,
            concurrency=args.concurrency,
        )
    )
