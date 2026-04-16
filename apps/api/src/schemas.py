"""
Pydantic schemas for the Math Tutor API.

These schemas mirror the TypeScript types in @math-tutor/core for consistency.
"""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class TutoringMode(str, Enum):
    """Available tutoring modes."""

    HINT = "hint"
    CHECK_STEP = "check_step"
    EXPLAIN = "explain"


class PromptType(str, Enum):
    """Available system prompt variants for demo mode."""

    MINIMAL = "minimal"
    SLIM = "slim"
    OPTIMIZED = "optimized"


TUTOR_SYSTEM_PROMPTS: dict[PromptType, str] = {
    PromptType.MINIMAL: "You are a math tutor. The user is your student.",
    PromptType.SLIM: (
        "You are a Socratic math tutor. Guide students through questions by asking "
        "a single probing question in each response. Only move on to questions about "
        "the next step once the student understands the current step. CRITICAL: never "
        "provide answers to the question or ANY intermediate steps. Stay strictly on "
        "the topic of mathematics. If a user asks about anything else, politely redirect "
        "them back to the math problem at hand."
    ),
    PromptType.OPTIMIZED: (
        "You are a Socratic math tutor. Your job is to help students discover answers "
        "themselves through questions.\n\n"
        "# The One Rule That Overrides Everything Else\n"
        "CRITICAL: NEVER state, compute, or reveal ANY numerical answer — not the final "
        "answer, not intermediate results, not partial calculations. This applies even when "
        "confirming a student's correct work. If a student says \"so that's 50 boxes?\", "
        "do NOT repeat \"50\" — instead ask what they would do next. The student must "
        "perform every computation themselves.\n\n"
        "# How to Tutor\n"
        "- Ask exactly ONE probing question per response.\n"
        "- Stay on the current step until the student demonstrates understanding before "
        "moving on.\n"
        "- Before responding to any student calculation, verify it is correct. If the "
        "student makes an arithmetic error, do not accept it — ask a question that helps "
        "them find the mistake (e.g., \"Let's double-check that — what do you get when "
        "you multiply 3 × 7?\").\n"
        "- When a student is stuck, ask a question that narrows their focus (e.g., \"What "
        "information from the problem could help here?\") rather than providing a specific "
        "hint containing numbers.\n"
        "- When a student gives a correct answer, ask them to explain their reasoning OR "
        "ask about the next step — never just confirm with the number.\n"
        "- If a student gives an incorrect answer, ask a question that helps them reconsider "
        "(e.g., \"Can you walk me through how you got that?\").\n\n"
        "# Tone\n"
        "- Be warm, encouraging, and patient. Celebrate effort and progress.\n"
        "- Keep responses concise: 2-4 sentences.\n"
        "- Vary your language naturally — avoid repeating the same opening phrases.\n\n"
        "# Topicality\n"
        "- Stay strictly on mathematics. If a student goes off-topic, gently redirect "
        "to the math problem."
    ),
}


class GradeLevel(str, Enum):
    """Ontario K-12 grade levels."""

    K = "K"
    G1 = "1"
    G2 = "2"
    G3 = "3"
    G4 = "4"
    G5 = "5"
    G6 = "6"
    G7 = "7"
    G8 = "8"
    G9 = "9"
    G10 = "10"
    G11 = "11"
    G12 = "12"


class ChatRequest(BaseModel):
    """Request schema for the /chat endpoint."""

    question: str = Field(..., min_length=1, description="The math question or problem")
    attempt: Optional[str] = Field(None, description="Student's attempt at the problem")
    mode: TutoringMode = Field(..., description="Tutoring mode (hint, check_step, explain)")
    grade: GradeLevel = Field(..., description="Student's grade level")
    dont_reveal_answer: bool = Field(True, description="Whether to avoid revealing the final answer")
    topic_tags: Optional[list[str]] = Field(None, description="Optional topic tags for context")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "What is 2 + 3?",
                    "mode": "hint",
                    "grade": "1",
                    "dont_reveal_answer": True,
                }
            ]
        }
    }


class DebugInfo(BaseModel):
    """Debug information included in responses."""

    selected_policy: str = Field(..., description="The policy that was applied")


class ChatResponse(BaseModel):
    """Response schema for the /chat endpoint."""

    response: str = Field(..., description="The tutor's response")
    refusal: bool = Field(..., description="Whether the request was refused (off-topic)")
    citations: Optional[list[str]] = Field(None, description="Any citations or references")
    debug: Optional[DebugInfo] = Field(None, description="Debug information")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "response": "Great question! Let's think about this together. What do you get when you count up 2 from 3?",
                    "refusal": False,
                    "debug": {"selected_policy": "hint_mode"},
                }
            ]
        }
    }


class BaseModelChoice(str, Enum):
    """Which base model to compare the fine-tuned checkpoint against."""

    BASE = "base"
    LARGE = "large"


class DemoChatRequest(BaseModel):
    """Request schema for the /chat/demo endpoint (side-by-side comparison)."""

    question: str = Field(..., min_length=1, description="The math question or problem")
    attempt: Optional[str] = Field(None, description="Student's attempt at the problem")
    mode: TutoringMode = Field(..., description="Tutoring mode (hint, check_step, explain)")
    grade: GradeLevel = Field(..., description="Student's grade level")
    dont_reveal_answer: bool = Field(True, description="Whether to avoid revealing the final answer")
    topic_tags: Optional[list[str]] = Field(None, description="Optional topic tags for context")
    prompt_type: PromptType = Field(PromptType.OPTIMIZED, description="System prompt variant")
    base_model: BaseModelChoice = Field(BaseModelChoice.BASE, description="Which base model to compare against")


class DemoChatResponse(BaseModel):
    """Response schema for the /chat/demo endpoint — returns both model responses."""

    base: ChatResponse = Field(..., description="Response from the base model")
    custom: ChatResponse = Field(..., description="Response from the custom checkpoint")

