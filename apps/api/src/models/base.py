from abc import ABC, abstractmethod
from typing import Optional

from ..schemas import GradeLevel, TutoringMode


class ModelAdapter(ABC):

    @abstractmethod
    async def generate_response(
        self,
        question: str,
        attempt: Optional[str],
        mode: TutoringMode,
        grade: GradeLevel,
        dont_reveal_answer: bool,
        topic_tags: Optional[list[str]] = None,
    ) -> tuple[str, str]:
        """Generate a tutoring response."""
        pass

    @abstractmethod
    def get_model_info(self) -> dict:
        """Get model info."""
        pass

