"""Model providers for LLM-as-a-Judge evaluation system.

Defines concrete ModelProvider implementations for different model backends.
The ModelProvider ABC itself lives in llm_judge_types.py to avoid circular imports.
"""

import asyncio
import sys
import time
from pathlib import Path
from typing import List, Optional

try:
    from ..utils import parse_reasoning_blocks
    from .llm_judge_types import ModelProvider, ConversationMessage
except ImportError:
    script_dir = Path(__file__).resolve().parent
    packages_dir = script_dir.parent.parent.parent
    if str(packages_dir) not in sys.path:
        sys.path.insert(0, str(packages_dir))
    from eval.utils import parse_reasoning_blocks
    from eval.llm_judge.llm_judge_types import ModelProvider, ConversationMessage


class TinkerProvider(ModelProvider):
    """Model provider using Tinker cloud inference.

    Wraps a Tinker sampling client, renderer, and tokenizer and delegates
    to the existing generate_response function in response_generation.py.
    """

    def __init__(self, sampling_client, renderer, tokenizer):
        self.client = sampling_client
        self.renderer = renderer
        self.tokenizer = tokenizer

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
        from .response_generation import generate_response

        return await generate_response(
            client=self.client,
            renderer=self.renderer,
            tokenizer=self.tokenizer,
            system_prompt=system_prompt,
            conversation_history=conversation_history,
            temperature=temperature,
            max_tokens=max_tokens,
            role=role,
            max_retries=max_retries,
            debug=debug,
            log_buffer=log_buffer,
        )

    def reset_conversation(self) -> None:
        from .response_generation import reset_debug_tracking

        reset_debug_tracking()


class GoogleGenAIProvider(ModelProvider):
    """Model provider using Google GenAI (Gemini / LearnLM) API.

    Handles role mapping (student -> user, tutor -> model) and rate limiting
    for the Google AI Studio free tier.
    """

    ROLE_MAP = {
        "student": "user",
        "tutor": "model",
        "user": "user",
        "assistant": "model",
    }

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-pro",
        requests_per_minute: int = 15,
    ):
        from google import genai

        self._genai = genai
        self._client = genai.Client(api_key=api_key)
        self.model_name = model_name

        self._request_times: list[float] = []
        self._rate_limit = requests_per_minute
        self._rate_lock: Optional[asyncio.Lock] = None

    async def _wait_for_rate_limit(self) -> None:
        """Wait if necessary to stay under the per-minute rate limit."""
        if self._rate_lock is None:
            self._rate_lock = asyncio.Lock()

        async with self._rate_lock:
            now = time.monotonic()
            self._request_times = [
                t for t in self._request_times if now - t < 60
            ]

            if len(self._request_times) >= self._rate_limit:
                wait_time = 60.0 - (now - self._request_times[0]) + 0.5
                if wait_time > 0:
                    await asyncio.sleep(wait_time)

            self._request_times.append(time.monotonic())

    def _build_contents(
        self, conversation_history: Optional[List[ConversationMessage]]
    ) -> list:
        """Convert conversation history to Google GenAI content objects."""
        types = self._genai.types
        contents = []
        if conversation_history:
            for msg in conversation_history:
                gemini_role = self.ROLE_MAP.get(msg.role, "user")
                contents.append(
                    types.Content(
                        role=gemini_role,
                        parts=[types.Part(text=msg.content)],
                    )
                )
        return contents

    async def generate_response(
        self,
        system_prompt: str,
        conversation_history: Optional[List[ConversationMessage]] = None,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        role: str = "student",
        max_retries: int = 3,
        debug: bool = False,
        log_buffer: Optional[List[str]] = None,
    ) -> tuple[str, Optional[str]]:
        types = self._genai.types

        def _log(msg: str) -> None:
            if log_buffer is not None:
                log_buffer.append(msg)
            else:
                print(msg)

        contents = self._build_contents(conversation_history)

        if not contents:
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part(text="Please respond.")],
                )
            ]

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        if debug:
            _log(f"\n{'=' * 80}")
            _log(f"DEBUG: GoogleGenAIProvider generating for role='{role}'")
            _log(f"   Model: {self.model_name}")
            _log(f"   Messages: {len(contents)}")
            _log(f"   System prompt length: {len(system_prompt)} chars")
            _log(f"{'=' * 80}\n")

        max_attempts = max_retries + 1
        last_error: Optional[Exception] = None

        for attempt in range(max_attempts):
            try:
                await self._wait_for_rate_limit()

                response = await self._client.aio.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )

                raw_output = response.text or ""

                if not raw_output:
                    _log(
                        "   Warning: Empty response from Google GenAI "
                        f"(attempt {attempt + 1}/{max_attempts})"
                    )
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(2**attempt)
                        continue
                    return "[ERROR: Empty response from model]", None

                content, thinking = parse_reasoning_blocks(raw_output)
                return content, thinking

            except Exception as e:
                last_error = e
                error_str = str(e)

                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    wait_time = 2 ** (attempt + 1) * 5
                    _log(
                        f"   Rate limited (attempt {attempt + 1}/{max_attempts}). "
                        f"Waiting {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)
                    continue

                _log(f"   Error generating response: {e}")
                if attempt < max_attempts - 1:
                    wait_time = 2**attempt
                    _log(
                        f"   Retrying in {wait_time}s "
                        f"(attempt {attempt + 1}/{max_attempts})..."
                    )
                    await asyncio.sleep(wait_time)
                    continue

                return f"[ERROR: {e}]", None

        return f"[ERROR: Max retries exceeded. Last error: {last_error}]", None
