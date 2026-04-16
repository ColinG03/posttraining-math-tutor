"""Model initialization for LLM-as-a-Judge evaluation system."""

import os
import sys
from pathlib import Path

try:
    from .custom_renderers import TutorStudentKimiRenderer
except ImportError:
    script_dir = Path(__file__).resolve().parent
    packages_dir = script_dir.parent.parent.parent
    if str(packages_dir) not in sys.path:
        sys.path.insert(0, str(packages_dir))
    from eval.llm_judge.custom_renderers import TutorStudentKimiRenderer

try:
    import tinker
    from tinker_cookbook import renderers, tokenizer_utils
    from tinker_cookbook.model_info import get_recommended_renderer_name
except ImportError:
    print("Error: Tinker SDK or tinker_cookbook not found.")
    sys.exit(1)

from .llm_judge_types import ModelClients, ModelProvider
from .providers import TinkerProvider, GoogleGenAIProvider


def _create_tinker_provider(
    service_client: tinker.ServiceClient,
    model_name: str,
    base_model: str | None = None,
    role_label: str = "model",
    renderer_override: str | None = None,
) -> TinkerProvider:
    """Create a TinkerProvider for a given model, handling checkpoints and renderer selection.

    Args:
        service_client: Tinker ServiceClient instance
        model_name: Model name or tinker:// checkpoint path
        base_model: Base model name for tokenizer/renderer when using a checkpoint
        role_label: Label for log messages (e.g. "Tutor", "Student", "Judge")
        renderer_override: If set, use this renderer name instead of the recommended one
    """
    is_checkpoint = model_name.startswith("tinker://")

    if is_checkpoint:
        if not base_model:
            raise ValueError(
                f"When using a tinker:// checkpoint path for {role_label}, "
                "you must also provide a base model name for tokenizer and renderer resolution."
            )
        model_for_config = base_model
        print(f"   Checkpoint path detected, using base model for config: {base_model}")
    else:
        model_for_config = model_name

    tokenizer = tokenizer_utils.get_tokenizer(model_for_config)

    if renderer_override:
        renderer_name = renderer_override
        print(f"   Renderer: {renderer_name} (overridden)")
    else:
        renderer_name = get_recommended_renderer_name(model_for_config)
        print(f"   Renderer: {renderer_name}")

    if not renderer_override and ("kimi" in model_for_config.lower() or renderer_name == "kimi_k2"):
        print(f"   Using custom TutorStudentKimiRenderer for role mapping")
        renderer = TutorStudentKimiRenderer(tokenizer)
    else:
        renderer = renderers.get_renderer(renderer_name, tokenizer)

    if is_checkpoint:
        sampling_client = service_client.create_sampling_client(model_path=model_name)
    else:
        sampling_client = service_client.create_sampling_client(base_model=model_name)

    return TinkerProvider(sampling_client, renderer, tokenizer)


def initialize_tutor_model(
    service_client: tinker.ServiceClient,
    tutor_model_name: str,
    tutor_base_model: str | None = None,
) -> TinkerProvider:
    """Initialize tutor model as a TinkerProvider."""
    print(f"Initializing tutor model: {tutor_model_name}")
    provider = _create_tinker_provider(
        service_client, tutor_model_name, base_model=tutor_base_model, role_label="Tutor"
    )
    print(f"   Tutor model initialized\n")
    return provider


def initialize_tutor_model_google(
    model_name: str = "gemini-2.5-pro",
    api_key: str | None = None,
    requests_per_minute: int = 15,
) -> GoogleGenAIProvider:
    """Initialize tutor model as a GoogleGenAIProvider (for LearnLM etc.)."""
    if api_key is None:
        api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY environment variable is required for Google provider.")
        sys.exit(1)

    print(f"Initializing tutor model (Google GenAI): {model_name}")
    provider = GoogleGenAIProvider(
        api_key=api_key,
        model_name=model_name,
        requests_per_minute=requests_per_minute,
    )
    print(f"   Tutor model initialized (Google GenAI)\n")
    return provider


def initialize_student_model(
    service_client: tinker.ServiceClient,
    model_name: str,
    renderer_override: str | None = None,
) -> TinkerProvider:
    """Initialize student model as a TinkerProvider."""
    print(f"Initializing student model: {model_name}")
    provider = _create_tinker_provider(
        service_client, model_name, role_label="Student", renderer_override=renderer_override
    )
    print(f"   Student model initialized\n")
    return provider


def initialize_judge_model(
    service_client: tinker.ServiceClient,
    model_name: str,
) -> TinkerProvider:
    """Initialize judge model as a TinkerProvider."""
    print(f"Initializing judge model: {model_name}")
    provider = _create_tinker_provider(service_client, model_name, role_label="Judge")
    print(f"   Judge model initialized\n")
    return provider


def initialize_all_models(
    service_client: tinker.ServiceClient,
    tutor_model_name: str,
    student_model_name: str = "moonshotai/Kimi-K2-Thinking",
    judge_model_name: str = "moonshotai/Kimi-K2-Thinking",
    tutor_base_model: str | None = None,
    tutor_provider: str = "tinker",
    student_renderer: str | None = None,
) -> ModelClients:
    """Initialize all model clients for LLM-as-a-judge evaluation.

    Args:
        service_client: Tinker ServiceClient instance
        tutor_model_name: Model name or path for tutor model
        student_model_name: Model name for student (default: Kimi-K2-Thinking)
        judge_model_name: Model name for judge (default: Kimi-K2-Thinking)
        tutor_base_model: Base model for tokenizer/renderer when tutor is a checkpoint
        tutor_provider: Provider for tutor model ("tinker" or "google")
        student_renderer: Override renderer for student model (e.g. "kimi_k25_disable_thinking")
    """
    print("=" * 80)
    print("INITIALIZING LLM-AS-A-JUDGE EVALUATION SYSTEM")
    print("=" * 80)
    print()

    student = initialize_student_model(service_client, student_model_name, renderer_override=student_renderer)
    judge = initialize_judge_model(service_client, judge_model_name)

    if tutor_provider == "google":
        tutor = initialize_tutor_model_google(model_name=tutor_model_name)
    else:
        tutor = initialize_tutor_model(
            service_client, tutor_model_name, tutor_base_model=tutor_base_model
        )

    print("=" * 80)
    print("ALL MODELS INITIALIZED")
    print("=" * 80)
    print(f"Tutor Model:     {tutor_model_name} (provider: {tutor_provider})")
    print(f"Student Model:   {student_model_name}")
    print(f"Judge Model:     {judge_model_name}")
    print()

    return ModelClients(
        tutor=tutor,
        tutor_model_name=tutor_model_name,
        student=student,
        student_model_name=student_model_name,
        judge=judge,
        judge_model_name=judge_model_name,
    )
