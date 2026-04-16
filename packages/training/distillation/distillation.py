import json
import math
import random
from pathlib import Path
from typing import List, Optional, Sequence

import chz
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.distillation.train_on_policy import Config
from tinker_cookbook.distillation.datasets import DistillationDatasetConfig, TeacherConfig
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder
from tinker_cookbook.rl.types import EnvGroupBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.model_info import get_recommended_renderer_name

from training.distillation.socratic_env import (
    SocraticEnvGroupBuilder,
    SeedContext,
    load_seeds_from_jsonl,
    create_socratic_env_group_builder,
    build_tutor_convo_prefix,
)


# Student profiles based on MathDial dataset and additional variations
# These profiles are general enough to apply to any math problem type
STUDENT_PROFILES = [
    "Steven is a 7th grade student. He has difficulty determining which pieces of information are relevant and which are irrelevant to solving the problem.",
    "DeAndre is a 7th grade student. He has problem with understanding of what steps or procedures are required to solve a problem.",
    "Winnie is a 7th grade student. She struggle to put the numbers in the correct order in the equation or determine the correct operation to use.",
    "Michael is a 7th grade student. He struggle to recognize the problem type and therefore do not know what strategy to use to solve it.",
    "Winnie is a 7th grade student. She has problem with understanding of underlying ideas and principles and a recognition of when to apply them.",
    # Additional profiles for diversity (general enough for any problem type)
    "Alex is a 7th grade student. They often rush through problems and make calculation errors because they don't check their work.",
    "Sam is a 7th grade student. They get confused when problems have multiple steps and sometimes forget what they were trying to find.",
    "Casey is a 7th grade student. They have difficulty understanding when to use different mathematical operations and often choose the wrong one.",
    "Riley is a 7th grade student. They sometimes misunderstand what the problem is asking and solve for the wrong quantity.",
    "Morgan is a 7th grade student. They have trouble organizing their work and lose track of intermediate steps in multi-step problems.",
]


def get_random_student_profile() -> str:
    """Return a random student profile from the available profiles."""
    return random.choice(STUDENT_PROFILES)


def load_system_prompt(variant: str = "optimized") -> str:
    """Load a Socratic system prompt from core/prompts/tutor_system_prompt.json.

    Used for both teacher and student system prompts during distillation.
    """
    prompt_path = (
        Path(__file__).resolve().parent.parent.parent
        / "core" / "prompts" / "tutor_system_prompt.json"
    )
    if prompt_path.exists():
        with open(prompt_path, "r") as f:
            prompts = json.load(f)
        if variant in prompts:
            return prompts[variant]
    raise FileNotFoundError(
        f"Could not load '{variant}' prompt from {prompt_path}. "
        "Ensure packages/core/prompts/tutor_system_prompt.json exists."
    )


class SocraticDataset(RLDataset):
    """Dataset that provides SocraticEnvGroupBuilder instances from seeds."""

    def __init__(
        self,
        seeds: List[SeedContext],
        batch_size: int,
        env_group_builder_factory: callable,
    ):
        self.seeds = seeds
        self.batch_size = batch_size
        self.env_group_builder_factory = env_group_builder_factory

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        batch_start = index * self.batch_size
        batch_end = min((index + 1) * self.batch_size, len(self.seeds))
        assert batch_start < batch_end, "Incorrect batch size"
        return [
            self.env_group_builder_factory(seed)
            for seed in self.seeds[batch_start:batch_end]
        ]

    def __len__(self) -> int:
        return math.ceil(len(self.seeds) / self.batch_size)


@chz.chz
class SocraticDatasetBuilder(RLDatasetBuilder):
    """Builder for Socratic tutoring datasets."""

    seeds_file: Path
    tutor_model_name: str
    student_model_name: str
    groups_per_batch: int
    num_envs: int = 1
    max_turns: int = 20
    limit: Optional[int] = None
    base_url: Optional[str] = None
    tutor_system_prompt: Optional[str] = None
    seeds_files: Optional[List[tuple[Path, Optional[int]]]] = None

    async def __call__(self) -> tuple[SocraticDataset, SocraticDataset | None]:
        if self.seeds_files is not None:
            seeds = []
            for seeds_file, file_limit in self.seeds_files:
                file_seeds = load_seeds_from_jsonl(
                    seeds_file, 
                    limit=file_limit,
                    id_prefix=seeds_file.stem
                )
                seeds.extend(file_seeds)
                print(f"Loaded {len(file_seeds)} seeds from {seeds_file.name} (total: {len(seeds)})")
        else:
            seeds = load_seeds_from_jsonl(self.seeds_file, limit=self.limit)

        if not seeds:
            raise ValueError("No seeds loaded; check seed files and limits.")

        service_client = tinker.ServiceClient(base_url=self.base_url)
        student_client = service_client.create_sampling_client(base_model=self.student_model_name)

        student_tokenizer = get_tokenizer(self.student_model_name)
        student_renderer_name = get_recommended_renderer_name(self.student_model_name)
        student_renderer = renderers.get_renderer(student_renderer_name, tokenizer=student_tokenizer)

        resolved_tutor_prompt = self.tutor_system_prompt

        def env_group_builder_factory(seed: SeedContext) -> SocraticEnvGroupBuilder:
            random_profile = get_random_student_profile()
            return create_socratic_env_group_builder(
                seed=seed,
                tutor_model_name=self.tutor_model_name,
                student_client=student_client,
                student_renderer=student_renderer,
                student_tokenizer=student_tokenizer,
                student_profile=random_profile,
                num_envs=self.num_envs,
                max_turns=self.max_turns,
                tutor_convo_prefix=build_tutor_convo_prefix(
                    seed.question, system_prompt=resolved_tutor_prompt
                ),
            )

        train_dataset = SocraticDataset(
            seeds=seeds,
            batch_size=self.groups_per_batch,
            env_group_builder_factory=env_group_builder_factory,
        )

        test_dataset = None

        return train_dataset, test_dataset


def build_socratic_config(
    tutor_model_name: str,
    student_model_name: str,
    teacher_model_name: str,
    learning_rate: float,
    max_tokens: int,
    log_path: str,
    groups_per_batch: int = 1,
    num_envs: int = 1,
    max_turns: int = 20,
    seeds_file: Optional[Path] = None,
    seeds_limit: Optional[int] = None,
    seeds_files: Optional[List[tuple[Path, Optional[int]]]] = None,
    base_url: Optional[str] = None,
    save_every: int = 20,
    teacher_system_prompt: Optional[str] = None,
    tutor_system_prompt: Optional[str] = None,
    load_checkpoint_path: Optional[str] = None,
    **kwargs,
) -> Config:
    """
    Build a Config for on-policy distillation using SocraticEnvGroupBuilder.

    The seeds initialize the SimulatedStudent (Kimi-K2) environment. Each seed
    provides a problem and optional initial error that seeds the first student
    turn, then the conversation plays out dynamically.

    The tutor sees a minimal system prompt by default (role identification only,
    no Socratic instruction). The teacher can be given a richer Socratic system
    prompt via teacher_system_prompt so its logprobs distill Socratic behavior
    into the tutor through the KL penalty.

    Each seed/environment gets a randomly selected student profile from a
    predefined list for diversity in simulated student behaviors.

    Args:
        tutor_model_name: Name of the tutor model (student being trained)
        student_model_name: Name of the simulated student model (e.g., Kimi-K2)
        teacher_model_name: Name of the teacher model for KL penalty
        learning_rate: Learning rate for training
        max_tokens: Maximum tokens per generation
        log_path: Path for logging and checkpoints
        groups_per_batch: Number of environment groups per batch
        num_envs: Number of environments per group
        max_turns: Maximum conversation turns
        seeds_file: Path to single JSONL seed file
        seeds_limit: Optional limit on seeds to load (with seeds_file)
        seeds_files: List of (file_path, limit) tuples for sequential loading
        base_url: Optional base URL for Tinker service
        save_every: Save checkpoint every N batches
        teacher_system_prompt: Socratic system prompt for the teacher. None
            means the teacher sees the same prompt as the tutor.
        tutor_system_prompt: System prompt for the tutor model. None uses
            the minimal default (role identification only, no Socratic
            instruction).
        load_checkpoint_path: Tinker checkpoint path to initialize weights
            from (e.g., from a prior off-policy run).
        **kwargs: Additional Config parameters (e.g., load_weights_only,
            reasoning_kl_multiplier)
    """
    if seeds_file is None and seeds_files is None:
        raise ValueError("Must provide either seeds_file or seeds_files")
    if seeds_file is not None and seeds_files is not None:
        raise ValueError("Cannot provide both seeds_file and seeds_files")

    dataset_config = DistillationDatasetConfig(
        dataset_builder=SocraticDatasetBuilder(
            seeds_file=seeds_file or Path(""),
            tutor_model_name=tutor_model_name,
            student_model_name=student_model_name,
            groups_per_batch=groups_per_batch,
            num_envs=num_envs,
            max_turns=max_turns,
            limit=seeds_limit,
            seeds_files=seeds_files,
            base_url=base_url,
            tutor_system_prompt=tutor_system_prompt,
        ),
        teacher_config=TeacherConfig(base_model=teacher_model_name),
        groups_per_batch=groups_per_batch,
    )

    config = Config(
        learning_rate=learning_rate,
        dataset_configs=[dataset_config],
        model_name=tutor_model_name,
        max_tokens=max_tokens,
        kl_penalty_coef=1.0,
        lora_rank=32,
        log_path=log_path,
        base_url=base_url,
        save_every=save_every,
        teacher_system_prompt=teacher_system_prompt,
        load_checkpoint_path=load_checkpoint_path,
        **kwargs,
    )

    return config


def build_offpolicy_socratic_config(
    tutor_model_name: str,
    teacher_model_name: str,
    learning_rate: float,
    max_tokens: int,
    log_path: str,
    groups_per_batch: int = 1,
    num_envs: int = 1,
    conversations_file: Optional[Path] = None,
    conversations_limit: Optional[int] = None,
    conversations_files: Optional[List[tuple[Path, Optional[int]]]] = None,
    base_url: Optional[str] = None,
    teacher_system_prompt: Optional[str] = "AUTO",
    student_system_prompt: Optional[str] = None,
    **kwargs,
) -> Config:
    """
    Build a Config for off-policy distillation using pre-existing conversation trajectories.
    
    The student (tutor being trained) sees a minimal system prompt via the environment
    (or a configurable Socratic prompt via student_system_prompt).
    The teacher sees a rich Socratic system prompt so its logprob distribution is
    strongly Socratic, giving a stronger KL distillation signal. This causes the
    student to learn Socratic behavior beyond what the prompt alone achieves.

    By default, loads the "optimized_v2" prompt from core/prompts/tutor_system_prompt.json
    for the teacher. Pass teacher_system_prompt=None to disable (teacher sees the same
    prompt as student).
    
    Args:
        tutor_model_name: Name of the tutor model (student being trained)
        teacher_model_name: Name of the teacher model for KL penalty
        learning_rate: Learning rate for training
        max_tokens: Maximum tokens per generation
        log_path: Path for logging and checkpoints
        groups_per_batch: Number of environment groups per batch
        num_envs: Number of environments per group (>= 2 enables GRPO contrastive signal)
        conversations_file: Path to single JSONL file with conversation trajectories
        conversations_limit: Optional limit on number of conversations to load
        conversations_files: List of (file_path, limit) tuples for sequential loading
        base_url: Optional base URL for Tinker service
        teacher_system_prompt: Socratic system prompt for the teacher. "AUTO" (default)
                              loads the optimized prompt. None disables the override
                              (teacher sees the same prompt as the student).
        student_system_prompt: Optional Socratic system prompt for the student (tutor
                              being trained). If None, uses the default minimal prompt.
                              Pass a named variant ("slim", "optimized_v2") or a raw string.
        **kwargs: Additional config parameters passed through to fork Config
        
    Returns:
        Config object configured for off-policy Socratic tutoring distillation
    """
    from training.distillation.offpolicy_dataset import OffPolicySocraticDatasetBuilder
    
    # Resolve teacher system prompt
    resolved_prompt = None
    if teacher_system_prompt == "AUTO":
        resolved_prompt = load_system_prompt("optimized_v2")
    elif teacher_system_prompt is not None:
        resolved_prompt = teacher_system_prompt
    
    # Resolve student system prompt (named variant or raw string)
    resolved_student_prompt = None
    if student_system_prompt is not None:
        try:
            resolved_student_prompt = load_system_prompt(student_system_prompt)
        except (FileNotFoundError, KeyError):
            resolved_student_prompt = student_system_prompt
    
    # Validate arguments
    if conversations_file is None and conversations_files is None:
        raise ValueError("Must provide either conversations_file or conversations_files")
    if conversations_file is not None and conversations_files is not None:
        raise ValueError("Cannot provide both conversations_file and conversations_files")
    
    # Create dataset config
    dataset_config = DistillationDatasetConfig(
        dataset_builder=OffPolicySocraticDatasetBuilder(
            conversations_file=conversations_file or Path(""),  # Dummy if using conversations_files
            tutor_model_name=tutor_model_name,
            groups_per_batch=groups_per_batch,
            num_envs=num_envs,
            limit=conversations_limit,
            conversations_files=conversations_files,
            base_url=base_url,
            student_system_prompt=resolved_student_prompt,
        ),
        teacher_config=TeacherConfig(base_model=teacher_model_name),
        groups_per_batch=groups_per_batch,
    )
    
    # Create config with kl_penalty_coef=1.0 and lora_rank=32
    config = Config(
        learning_rate=learning_rate,
        dataset_configs=[dataset_config],
        model_name=tutor_model_name,
        max_tokens=max_tokens,
        kl_penalty_coef=1.0,
        lora_rank=32,
        log_path=log_path,
        base_url=base_url,
        teacher_system_prompt=resolved_prompt,
        **kwargs,
    )

    return config


class MathDialSFTDataset:
    """In-memory supervised dataset for mathdial conversation trajectories."""

    def __init__(self, data: list, batch_size: int):
        self.data = data
        self.batch_size = batch_size

    def get_batch(self, index: int) -> list:
        start = index * self.batch_size
        end = min(start + self.batch_size, len(self.data))
        return self.data[start:end]

    def set_epoch(self, seed: int = 0):
        rng = random.Random(seed)
        rng.shuffle(self.data)

    def __len__(self) -> int:
        return math.ceil(len(self.data) / self.batch_size)


def build_sft_config(
    tutor_model_name: str,
    learning_rate: float,
    max_tokens: int,
    log_path: str,
    batch_size: int = 10,
    conversations_file: Optional[Path] = None,
    conversations_limit: Optional[int] = None,
    conversations_files: Optional[List[tuple[Path, Optional[int]]]] = None,
    base_url: Optional[str] = None,
    **kwargs,
):
    """
    Build a supervised learning Config for pure SFT on conversation trajectories.

    Uses tinker_cookbook's supervised learning pipeline with cross-entropy loss.
    Each conversation trajectory is converted to a training example where loss is
    computed only on assistant (tutor) tokens.

    Args:
        tutor_model_name: Name of the tutor model being trained (e.g., Qwen/Qwen3-8B)
        learning_rate: Learning rate for training
        max_tokens: Maximum token length per training example
        log_path: Path for logging and checkpoints
        batch_size: Number of training examples per batch
        conversations_file: Path to single JSONL file with conversation trajectories
        conversations_limit: Optional limit on number of conversations to load
        conversations_files: List of (file_path, limit) tuples for sequential loading
        base_url: Optional base URL for Tinker service
        **kwargs: Additional config parameters passed to train.Config

    Returns:
        tinker_cookbook.supervised.train.Config configured for SFT
    """
    from tinker_cookbook.supervised import train as sl_train
    from tinker_cookbook.supervised.data import conversation_to_datum
    from tinker_cookbook.model_info import get_recommended_renderer_name

    from training.distillation.offpolicy_env import load_trajectories_from_jsonl

    # Validate arguments
    if conversations_file is None and conversations_files is None:
        raise ValueError("Must provide either conversations_file or conversations_files")
    if conversations_file is not None and conversations_files is not None:
        raise ValueError("Cannot provide both conversations_file and conversations_files")

    # Load trajectories
    if conversations_files is not None:
        trajectories = []
        for file_path, file_limit in conversations_files:
            batch = load_trajectories_from_jsonl(file_path, limit=file_limit)
            trajectories.extend(batch)
            print(f"Loaded {len(batch)} trajectories from {file_path.name} (total: {len(trajectories)})")
    else:
        trajectories = load_trajectories_from_jsonl(conversations_file, limit=conversations_limit)
        print(f"Loaded {len(trajectories)} trajectories from {conversations_file.name}")

    # Set up renderer and tokenizer
    tokenizer = get_tokenizer(tutor_model_name)
    renderer_name = get_recommended_renderer_name(tutor_model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)

    # Convert each trajectory to a supervised Datum
    system_prompt = (
        "You are a friendly math tutor. Help the student learn by "
        "asking guiding questions rather than giving the answer directly."
    )
    datums = []
    skipped = 0
    for traj in trajectories:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Math Problem: {traj.question}\n\nPlease help the student work through this problem step by step."},
        ]
        for msg in traj.messages:
            role = "user" if msg.role == "student" else "assistant"
            messages.append({"role": role, "content": msg.content})

        # Skip trajectories with no assistant messages
        if not any(m["role"] == "assistant" for m in messages):
            skipped += 1
            continue

        datum = conversation_to_datum(messages, renderer, max_tokens)
        datums.append(datum)

    if skipped:
        print(f"Skipped {skipped} trajectories with no tutor messages")
    print(f"Created {len(datums)} training examples")

    # Create dataset
    dataset = MathDialSFTDataset(datums, batch_size=batch_size)

    # Build a thin wrapper that satisfies SupervisedDatasetBuilder.__call__ protocol
    class _DatasetHolder:
        def __call__(self):
            return dataset, None
    dataset_builder = _DatasetHolder()

    config = sl_train.Config(
        log_path=log_path,
        model_name=tutor_model_name,
        dataset_builder=dataset_builder,
        learning_rate=learning_rate,
        lora_rank=32,
        base_url=base_url,
        **kwargs,
    )

    return config
