#!/usr/bin/env python3
"""
LLM-as-a-Judge Socratic Evaluation

Initializes model providers for LLM-as-a-judge evaluation system:
- Tutor model: The model being evaluated (specified via CLI). Supports Tinker and Google GenAI backends.
- Student model: Configurable via --student-model (default: Kimi-K2-Thinking, acts as confused student)
- Judge model: Configurable via --judge-model (default: Kimi-K2-Thinking, evaluates tutoring trajectories)

Usage:
    python socratic_eval_llm_judge.py --tutor-model Qwen/Qwen3-8B --prompt-type slim
    
    python socratic_eval_llm_judge.py --tutor-model learnlm-1.5-pro-experimental --tutor-provider google --prompt-type slim --num-conversations 50
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

try:
    from .checkpointing import load_checkpoint, find_latest_checkpoint
    from .model_initialization import initialize_all_models
    from .data_loading import load_gsm8k_dataset
    from .orchestration import run_conversations
except ImportError:
    import sys
    from pathlib import Path
    script_dir = Path(__file__).resolve().parent
    packages_dir = script_dir.parent.parent.parent
    if str(packages_dir) not in sys.path:
        sys.path.insert(0, str(packages_dir))
    from eval.llm_judge.checkpointing import load_checkpoint, find_latest_checkpoint
    from eval.llm_judge.model_initialization import initialize_all_models
    from eval.llm_judge.data_loading import load_gsm8k_dataset
    from eval.llm_judge.orchestration import run_conversations

try:
    import tinker
    
    tinker_version = getattr(tinker, '__version__', 'unknown')
    print(f"Using tinker version: {tinker_version}")
    if tinker_version != '0.8.0':
        print(f"Warning: Expected tinker 0.8.0, but found {tinker_version}")
        print(f"   This may cause issues with get_tokenizer() method")
except ImportError:
    print("Error: Tinker SDK not found.")
    print("\nPlease install the Tinker Python SDK")
    sys.exit(1)


def sanitize_model_name(model_name: str) -> str:
    """Sanitize model name for filesystem use by replacing special characters."""
    sanitized = model_name.replace("/", "_")
    sanitized = sanitized.replace("\\", "_")
    sanitized = sanitized.replace(":", "_")
    sanitized = sanitized.replace("*", "_")
    sanitized = sanitized.replace("?", "_")
    sanitized = sanitized.replace('"', "_")
    sanitized = sanitized.replace("<", "_")
    sanitized = sanitized.replace(">", "_")
    sanitized = sanitized.replace("|", "_")
    sanitized = sanitized.replace(" ", "_")
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    sanitized = sanitized.strip("_")
    return sanitized


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run LLM-as-a-Judge Socratic evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run evaluation with a Tinker base model
    python socratic_eval_llm_judge.py --tutor-model Qwen/Qwen3-8B --prompt-type slim
    
    # Run evaluation with Google Gemini (has LearnLM learning-science capabilities)
    python socratic_eval_llm_judge.py --tutor-model gemini-2.5-pro --tutor-provider google --prompt-type slim --num-conversations 50
    
    # Run evaluation with unprompted baseline (no socratic instructions)
    python socratic_eval_llm_judge.py --tutor-model Qwen/Qwen3-8B --prompt-type unprompted
    
    # Run evaluation with a Tinker checkpoint path
    python socratic_eval_llm_judge.py --tutor-model tinker://checkpoint/path --tutor-base-model Qwen/Qwen3-8B --prompt-type slim
    
    # Run with specific number of conversations
    python socratic_eval_llm_judge.py --tutor-model Qwen/Qwen3-8B --prompt-type slim --num-conversations 10
    
    # Resume from a previous run (subdirectory name within llm_judge/llm_judge_outputs)
    python socratic_eval_llm_judge.py --tutor-model Qwen/Qwen3-8B --prompt-type slim --resume socratic_eval_20240101_120000
    
    # Specify custom output filename or subdirectory/filename
    python socratic_eval_llm_judge.py --tutor-model Qwen/Qwen3-8B --prompt-type slim --output my_results.json
        """,
    )
    
    parser.add_argument(
        "--tutor-model",
        type=str,
        required=True,
        help="Tutor model name or Tinker checkpoint path (the model being evaluated)",
    )
    parser.add_argument(
        "--tutor-base-model",
        type=str,
        default=None,
        help="Base model name for tokenizer/renderer when --tutor-model is a tinker:// checkpoint (e.g. Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--tutor-provider",
        type=str,
        choices=["tinker", "google"],
        default="tinker",
        help="Provider backend for the tutor model: 'tinker' (default) or 'google' (Google AI Studio / LearnLM)",
    )
    parser.add_argument(
        "--student-model",
        type=str,
        default="moonshotai/Kimi-K2-Thinking",
        help="Student model name (default: moonshotai/Kimi-K2-Thinking)",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="moonshotai/Kimi-K2-Thinking",
        help="Judge model name (default: moonshotai/Kimi-K2-Thinking)",
    )
    parser.add_argument(
        "--student-renderer",
        type=str,
        default=None,
        help="Override renderer for the student model (e.g. 'kimi_k25_disable_thinking' for non-thinking Kimi-K2.5). Defaults to the recommended renderer for the student model.",
    )
    parser.add_argument(
        "--student-prompt-version",
        type=str,
        default="current",
        choices=["current", "original"],
        help="Student system prompt version. 'current' (default) uses the stronger prompt. 'original' uses the March 2026 prompt (explicit <think> error-planning) that was used for all existing bulk evals.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).parent.parent / "datasets" / "gsm8k_test_1000.jsonl",
        help="Path to GSM8K dataset JSONL file",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=10,
        help="Maximum number of conversation turns (default: 10)",
    )
    parser.add_argument(
        "--num-conversations",
        type=int,
        default=None,
        help="Number of conversations to run (default: all in dataset, or first 1000)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename or subdirectory/filename within llm_judge/llm_judge_outputs (default: socratic_eval_<timestamp>.json)",
    )
    parser.add_argument(
        "--prompt-type",
        type=str,
        choices=["slim", "optimized", "optimized_v2", "unprompted", "learnlm"],
        required=True,
        help="Type of tutor prompt to use: 'slim', 'optimized', 'optimized_v2', 'unprompted' (no socratic instructions), or 'learnlm' (Google's recommended Socratic prompt for Gemini)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print detailed debug information about messages being sent to models",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=395,
        help="Number of conversations to process concurrently per batch (default: 395, max: 400 — Tinker's hard limit). Reduce when running multiple evals simultaneously.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=50,
        help="Save checkpoint every N conversations (default: 50). For 1000 conversations, this creates 20 checkpoints.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Subdirectory name within llm_judge/llm_judge_outputs to resume from (e.g., socratic_eval_20240101_120000). Will automatically load the latest checkpoint.",
    )
    
    args = parser.parse_args()
    
    # Tinker API key is always required (student + judge always use Tinker)
    api_key = os.getenv("TINKER_API_KEY")
    if not api_key:
        print("Error: Tinker API key required (student and judge models run on Tinker).")
        print("   Set TINKER_API_KEY environment variable or add to .env file")
        sys.exit(1)
    
    # Google API key required when tutor provider is google
    if args.tutor_provider == "google":
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            print("Error: GOOGLE_API_KEY environment variable is required when --tutor-provider is 'google'.")
            print("   Get an API key from https://aistudio.google.com/apikey")
            sys.exit(1)
    
    # Base output directory is always llm_judge/llm_judge_outputs
    base_output_dir = Path(__file__).parent / "llm_judge_outputs"
    base_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Handle resume mode
    resume_dir = None
    original_num_conversations = args.num_conversations
    checkpoint_metadata_for_main = None
    
    if args.resume:
        resume_dir = base_output_dir / args.resume
        if not resume_dir.exists() or not resume_dir.is_dir():
            print(f"Error: Resume path does not exist or is not a directory: {resume_dir}")
            sys.exit(1)
        
        output_filename = f"{resume_dir.name}.json"
        args.output = resume_dir.parent / output_filename
        
        print(f"Resuming from: {resume_dir}")
        print(f"Final results will be saved to: {resume_dir / 'results.json'}\n")
        
        latest_checkpoint = find_latest_checkpoint(resume_dir)
        if latest_checkpoint:
            _, checkpoint_metadata_for_main = load_checkpoint(latest_checkpoint)
            
            checkpoint_prompt_type = checkpoint_metadata_for_main.get("prompt_type")
            if checkpoint_prompt_type:
                if args.prompt_type != checkpoint_prompt_type:
                    print(f"Error: Prompt type mismatch when resuming!")
                    print(f"   Checkpoint has: {checkpoint_prompt_type}")
                    print(f"   Command line has: {args.prompt_type}")
                    print(f"   Checkpoints can only be resumed with the same prompt type.")
                    sys.exit(1)
        
        if args.max_turns == 10:
            args.max_turns = None
        if args.checkpoint_interval == 50:
            args.checkpoint_interval = None
        if args.prompt_type == "slim":
            args.prompt_type = None
    else:
        if args.output is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            sanitized_model = sanitize_model_name(args.tutor_model)
            prompt_type = args.prompt_type if args.prompt_type else "slim"
            args.output = base_output_dir / f"socratic_eval_{sanitized_model}_{prompt_type}_{timestamp}.json"
        else:
            output_path = Path(args.output)
            if output_path.is_absolute():
                print(f"Warning: Absolute path provided for --output. Using as-is: {output_path}")
                args.output = output_path
            else:
                args.output = base_output_dir / output_path
    
    try:
        print("Connecting to Tinker...")
        service_client = tinker.ServiceClient(api_key=api_key)
        print("Connected successfully\n")
        
        model_clients = initialize_all_models(
            service_client,
            args.tutor_model,
            args.student_model,
            args.judge_model,
            tutor_base_model=args.tutor_base_model,
            tutor_provider=args.tutor_provider,
            student_renderer=args.student_renderer,
        )
        
        if not args.dataset.exists():
            print(f"Error: Dataset file {args.dataset} not found")
            sys.exit(1)
        
        print(f"Loading dataset: {args.dataset}")
        if args.resume and original_num_conversations is None and checkpoint_metadata_for_main:
            if checkpoint_metadata_for_main.get("total_problems"):
                dataset_limit = checkpoint_metadata_for_main["total_problems"]
                print(f"Using num_conversations from checkpoint for dataset loading: {dataset_limit}")
            else:
                raise ValueError(
                    "Checkpoint missing 'total_problems' metadata. "
                    "Cannot resume without knowing the original target number of conversations. "
                    "Please create a new checkpoint with the updated checkpointing code."
                )
        else:
            dataset_limit = args.num_conversations if args.num_conversations is not None else 1000
        problems = load_gsm8k_dataset(args.dataset, limit=dataset_limit)
        print(f"Loaded {len(problems)} problems\n")
        
        results = asyncio.run(
            run_conversations(
                model_clients=model_clients,
                problems=problems,
                max_turns=args.max_turns,
                output_path=args.output,
                num_conversations=args.num_conversations,
                prompt_type=args.prompt_type,
                tutor_model_name=args.tutor_model,
                debug=args.debug,
                checkpoint_interval=args.checkpoint_interval,
                resume_path=resume_dir,
                dataset_path=args.dataset,
                concurrency=args.concurrency,
                student_prompt_version=args.student_prompt_version,
            )
        )
        
        dir_name = args.output.stem if args.output.suffix == ".json" else args.output.name
        checkpoint_dir = args.output.parent / dir_name
        final_results_path = checkpoint_dir / "results.json"
        print(f"Evaluation complete! Results saved to {final_results_path}")
        
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback
        traceback.print_exc()
        print("\nTroubleshooting:")
        print("  1. Check your API key is correct")
        if args.tutor_provider == "google":
            print("  2. Verify GOOGLE_API_KEY is set correctly")
            print("  3. Check Google AI Studio rate limits and quotas")
        else:
            print("  2. Verify the tutor model name/path is correct")
            print("  3. Check Tinker service status")
        print("  4. Verify the dataset file path is correct")
        sys.exit(1)


if __name__ == "__main__":
    main()
