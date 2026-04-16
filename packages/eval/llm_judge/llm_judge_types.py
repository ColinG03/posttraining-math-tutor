from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ConversationMessage:
    """Represents a single message in a conversation."""
    role: str  # "tutor" or "student"
    content: str
    turn: int
    thinking: Optional[str] = None


@dataclass
class ConversationResult:
    """Result of a single tutoring conversation."""
    problem_id: str
    problem: str
    expected_answer: str
    student_profile: str
    messages: List['ConversationMessage'] = field(default_factory=list)
    judge_evaluation: Optional[str] = None
    judge_scores: Optional[dict] = None
    final_turn: int = 0
    student_solved: bool = False
    conversation_duration_seconds: Optional[float] = None


class ModelProvider(ABC):
    """Abstract base class for model providers.

    Implementations wrap different model backends (Tinker, Google GenAI, etc.)
    behind a uniform interface for response generation.
    """

    @abstractmethod
    async def generate_response(
        self,
        system_prompt: str,
        conversation_history: Optional[List[ConversationMessage]] = None,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        role: str = "student",
        max_retries: int = 1,
        debug: bool = False,
        log_buffer: Optional[List[str]] = None,
    ) -> tuple[str, Optional[str]]:
        """Generate a model response.

        Args:
            system_prompt: System prompt
            conversation_history: Previous messages (only content is used)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            role: Role for generation ("tutor" or "student")
            max_retries: Max retries for incomplete outputs
            debug: Print debug info
            log_buffer: Optional list to append log messages

        Returns:
            Tuple of (content, thinking) where thinking may be None
        """
        ...

    def reset_conversation(self) -> None:
        """Reset per-conversation state. Called at the start of each conversation."""
        pass


@dataclass
class ModelClients:
    """Container for initialized model providers."""
    tutor: ModelProvider
    tutor_model_name: str
    student: ModelProvider
    student_model_name: str
    judge: ModelProvider
    judge_model_name: str
