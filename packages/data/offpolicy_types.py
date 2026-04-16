from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from pydantic import BaseModel, Field, field_validator


# --- Pydantic schemas for strict validation ---


class ConversationMessageSchema(BaseModel):
    """Strict schema for a single message in a conversation."""

    role: str = Field(..., pattern="^(tutor|student)$")
    content: str = Field(..., min_length=1)
    turn: int = Field(..., ge=0)


class ConversationTrajectorySchema(BaseModel):
    """Strict schema for a complete conversation trajectory."""

    id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    expected_answer: str = Field(default="")
    messages: List[ConversationMessageSchema] = Field(
        ..., min_length=2, description="At least one tutor-student exchange"
    )
    source: str = Field(default="", pattern="^(mathdial|socraticmath|)$")
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("messages")
    @classmethod
    def must_have_tutor_and_student(cls, v: List[ConversationMessageSchema]) -> List[ConversationMessageSchema]:
        roles = {m.role for m in v}
        if "tutor" not in roles:
            raise ValueError("At least one tutor message required")
        if "student" not in roles:
            raise ValueError("At least one student message required")
        return v


# --- Dataclasses (runtime representation) ---


@dataclass
class ConversationMessage:
    """
    Represents a single message in a conversation trajectory.

    Attributes:
        role: "tutor" or "student"
        content: Message content (strategy tags removed for MathDial)
        turn: Turn number (0-indexed)
    """

    role: str
    content: str
    turn: int


@dataclass
class ConversationTrajectory:
    """
    Represents a complete conversation trajectory for off-policy distillation.

    This format is used to store processed conversations from MathDial and
    SocraticMATH datasets before converting them to training examples.

    Attributes:
        id: Unique identifier for this conversation
        question: Original problem/question
        expected_answer: Ground truth answer
        messages: Full conversation history (list of ConversationMessage)
        source: Dataset source ("mathdial" or "socraticmath")
        metadata: Additional information (student_profile, etc.)
    """

    id: str
    question: str
    expected_answer: str
    messages: List[ConversationMessage] = field(default_factory=list)
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def validate_trajectory_schema(traj: ConversationTrajectory) -> ConversationTrajectory:
    """
    Validate a ConversationTrajectory against the strict schema.
    Raises ValidationError if invalid.
    """
    msg_schemas = [
        ConversationMessageSchema(role=m.role, content=m.content.strip(), turn=m.turn)
        for m in traj.messages
    ]
    ConversationTrajectorySchema(
        id=traj.id,
        question=traj.question,
        expected_answer=traj.expected_answer,
        messages=msg_schemas,
        source=traj.source,
        metadata=traj.metadata,
    )
    return traj


def trajectory_to_schema(traj: ConversationTrajectory) -> ConversationTrajectorySchema:
    """Convert ConversationTrajectory to validated schema."""
    return ConversationTrajectorySchema(
        id=traj.id,
        question=traj.question,
        expected_answer=traj.expected_answer,
        messages=[
            ConversationMessageSchema(role=m.role, content=m.content, turn=m.turn)
            for m in traj.messages
        ],
        source=traj.source,
        metadata=traj.metadata,
    )
