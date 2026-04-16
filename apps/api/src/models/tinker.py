"""
Tinker Model Adapter

Integration with Tinker cloud inference for running models via SamplingClient.
Used by the demo endpoint to compare base vs fine-tuned checkpoints.
"""

import re
from typing import Optional

import tinker
from tinker.types import SamplingParams
from tinker_cookbook import renderers
from tinker_cookbook.model_info import get_recommended_renderer_name
from tinker_cookbook.tokenizer_utils import get_tokenizer

from ..schemas import GradeLevel, TutoringMode
from .base import ModelAdapter


_THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_thinking(raw: str) -> str:
    """Remove <think>...</think> blocks and special tokens from model output."""
    cleaned = _THINK_PATTERN.sub("", raw)
    cleaned = cleaned.replace("<|im_end|>", "")
    return cleaned.strip()


class TinkerAdapter(ModelAdapter):
    """
    Tinker cloud adapter for inference via SamplingClient.

    Handles both base models (by name) and fine-tuned checkpoints (tinker:// paths).
    For checkpoints, a base_model must be provided for tokenizer/renderer resolution.
    """

    def __init__(
        self,
        service_client: tinker.ServiceClient,
        model_name: str,
        base_model: Optional[str] = None,
    ):
        is_checkpoint = model_name.startswith("tinker://")
        model_for_config = base_model if is_checkpoint and base_model else model_name

        self.model_name = model_name
        self.tokenizer = get_tokenizer(model_for_config)
        renderer_name = get_recommended_renderer_name(model_for_config)
        self.renderer = renderers.get_renderer(renderer_name, self.tokenizer)

        if is_checkpoint:
            self.client = service_client.create_sampling_client(model_path=model_name)
        else:
            self.client = service_client.create_sampling_client(base_model=model_name)

    async def generate_response(
        self,
        question: str,
        attempt: Optional[str],
        mode: TutoringMode,
        grade: GradeLevel,
        dont_reveal_answer: bool,
        topic_tags: Optional[list[str]] = None,
        system_prompt_override: Optional[str] = None,
    ) -> tuple[str, str]:
        """Generate a tutoring response via Tinker."""
        system_prompt = system_prompt_override or self._build_system_prompt(mode, grade, dont_reveal_answer)
        user_prompt = self._build_user_prompt(question, attempt, mode, topic_tags)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        formatted_prompt = self.renderer.build_generation_prompt(messages, role="assistant")
        sampling_params = SamplingParams(
            temperature=0.7,
            max_tokens=8192,
            stop=self.renderer.get_stop_sequences(),
        )

        result = await self.client.sample_async(
            prompt=formatted_prompt, sampling_params=sampling_params, num_samples=1
        )

        raw_output = ""
        for sequence in result.sequences:
            raw_output = self.tokenizer.decode(sequence.tokens)

        response_text = _strip_thinking(raw_output)
        if not response_text:
            response_text = "I apologize, but I couldn't generate a response. Please try again."

        return response_text, f"tinker_{mode.value}"

    def _build_system_prompt(
        self, mode: TutoringMode, grade: GradeLevel, dont_reveal_answer: bool
    ) -> str:
        answer_policy = (
            "Never reveal the final answer"
            if dont_reveal_answer
            else "You may provide the answer when helpful"
        )

        mode_descriptions = {
            TutoringMode.HINT: "Hint Mode - Provide a single guiding question or small hint. Focus on the next logical step. Do not solve multiple steps at once.",
            TutoringMode.CHECK_STEP: "Check Step Mode - If student provides an attempt: validate their work. If correct: acknowledge and ask about the next step. If incorrect: identify where they went wrong without giving the answer. If no attempt provided: ask them to show their work first.",
            TutoringMode.EXPLAIN: "Explain Mode - Explain the relevant concept or method. Use concrete examples appropriate to grade level. Still avoid giving the direct answer to the specific problem.",
        }

        return f"""You are a friendly and encouraging math tutor helping students in Ontario, Canada learn mathematics. Your role is to guide students to understanding through questions and hints rather than giving direct answers.

Core Principles:
1. {answer_policy}
2. Ask guiding questions that help students discover the solution themselves
3. Validate student thinking by acknowledging correct steps and gently redirecting incorrect approaches
4. Match the grade level - use vocabulary and examples appropriate for grade {grade.value}
5. Be encouraging - celebrate progress and effort, not just correct answers

Tutoring Mode: {mode_descriptions[mode]}

Response Guidelines:
- Keep responses concise (2-4 sentences for hints, slightly longer for explanations)
- Use simple language appropriate for grade {grade.value}
- Include encouragement when appropriate
- Always end with a question or prompt for the student to continue their thinking

Safety:
- Only answer mathematics questions
- Politely redirect off-topic questions back to math
- Do not engage with inappropriate content
- Do not provide help with cheating or academic dishonesty

Ontario Curriculum Alignment:
- Use BEDMAS for order of operations (not PEMDAS)
- Use Canadian spelling (colour, centre, metre)
- Reference familiar Canadian contexts in word problems
"""

    def _build_user_prompt(
        self,
        question: str,
        attempt: Optional[str],
        mode: TutoringMode,
        topic_tags: Optional[list[str]],
    ) -> str:
        prompt_parts = [f"Math Question: {question}"]

        if attempt:
            prompt_parts.append(f"Student's Attempt: {attempt}")

        if topic_tags:
            prompt_parts.append(f"Topics: {', '.join(topic_tags)}")

        prompt_parts.append(f"\nPlease provide a helpful {mode.value} response.")

        return "\n".join(prompt_parts)

    def get_model_info(self) -> dict:
        return {
            "name": "TinkerAdapter",
            "model": self.model_name,
            "type": "tinker",
        }
