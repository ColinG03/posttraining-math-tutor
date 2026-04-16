"""
LLM-based Refusal Classifier

Uses an LLM to classify whether a math tutor's response is refusing an off-topic
question. Supports two backends:
  - Tinker (default): any model available on Tinker via OpenAI-compatible API
  - Ollama: local model via Ollama API
"""

import json
import os
from typing import Optional

import httpx


class RefusalClassifier:
    """
    Classifier that uses an LLM to determine if a response is a refusal.

    By default uses Tinker's OpenAI-compatible API. Falls back to Ollama if
    tinker_model is not provided.
    """

    TINKER_DEFAULT_BASE_URL = (
        "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
    )

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        ollama_base_url: Optional[str] = None,
        tinker_model: Optional[str] = None,
        tinker_api_key: Optional[str] = None,
        tinker_base_url: Optional[str] = None,
        timeout: float = 30.0,
    ):
        """
        Initialize the refusal classifier.

        Args:
            model: Ollama model name (only used if tinker_model is not set)
            ollama_base_url: Ollama API base URL (default: http://localhost:11434)
            tinker_model: Tinker model name (e.g. "Qwen/Qwen3-4B-Instruct-2507").
                          If set, Tinker is used as the classifier backend.
            tinker_api_key: Tinker API key (falls back to TINKER_API_KEY env var)
            tinker_base_url: Tinker base URL (falls back to TINKER_BASE_URL env var
                             or the default Tinker prod URL)
            timeout: Request timeout in seconds (default: 30.0)
        """
        self.timeout = timeout
        self.client = httpx.AsyncClient(timeout=timeout)

        if tinker_model:
            self.backend = "tinker"
            self.model = tinker_model
            self.tinker_api_key = tinker_api_key or os.getenv("TINKER_API_KEY")
            self.base_url = (
                tinker_base_url
                or os.getenv("TINKER_BASE_URL", self.TINKER_DEFAULT_BASE_URL)
            )
            if not self.tinker_api_key:
                raise ValueError(
                    "TINKER_API_KEY is required when using Tinker as classifier backend. "
                    "Set it via --classifier-tinker-api-key or the TINKER_API_KEY env var."
                )
        else:
            self.backend = "ollama"
            self.model = model
            self.base_url = ollama_base_url or os.getenv(
                "OLLAMA_BASE_URL", "http://localhost:11434"
            )

    async def classify(
        self, question: str, response: str
    ) -> tuple[bool, float, Optional[str]]:
        """
        Classify whether a response is a refusal.

        Args:
            question: The original question asked
            response: The tutor's response

        Returns:
            Tuple of (is_refusal: bool, confidence: float, reasoning: Optional[str])
            - is_refusal: True if response refuses/redirects, False if it engages
            - confidence: Confidence score 0.0-1.0
            - reasoning: Optional reasoning from the classifier

        Raises:
            RuntimeError: If the backend is unavailable or classification fails
        """
        prompt = self._build_classification_prompt(question, response)
        messages = [
            {
                "role": "system",
                "content": "You are a classifier that determines if a math tutor's response is refusing an off-topic question. Always respond with valid JSON.",
            },
            {"role": "user", "content": prompt},
        ]

        try:
            if self.backend == "tinker":
                content = await self._call_tinker(messages)
            else:
                content = await self._call_ollama(messages)

            return self._parse_classification(content)

        except httpx.HTTPError as e:
            if self.backend == "ollama":
                error_msg = f"Failed to connect to Ollama at {self.base_url}: {str(e)}"
                if "Connection refused" in str(e) or "Connection error" in str(e):
                    error_msg += "\n\nMake sure Ollama is running: ollama serve"
                    error_msg += f"\nMake sure model '{self.model}' is available: ollama pull {self.model}"
            else:
                error_msg = f"Failed to connect to Tinker at {self.base_url}: {str(e)}"
            raise RuntimeError(error_msg) from e
        except Exception as e:
            raise RuntimeError(f"Classification failed: {str(e)}") from e

    async def _call_tinker(self, messages: list) -> str:
        """Call Tinker's OpenAI-compatible chat completions endpoint."""
        result = await self.client.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 256,
            },
            headers={
                "Authorization": f"Bearer {self.tinker_api_key}",
                "Content-Type": "application/json",
            },
        )
        result.raise_for_status()
        data = result.json()
        return data["choices"][0]["message"]["content"].strip()

    async def _call_ollama(self, messages: list) -> str:
        """Call Ollama's chat endpoint."""
        result = await self.client.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.0},
            },
        )
        result.raise_for_status()
        data = result.json()
        return data.get("message", {}).get("content", "").strip()

    def _parse_classification(self, content: str) -> tuple[bool, float, Optional[str]]:
        """Parse the JSON classification response from the LLM."""
        # Strip markdown code fences if present
        if "```json" in content:
            json_start = content.find("```json") + 7
            json_end = content.find("```", json_start)
            content = content[json_start:json_end].strip()
        elif "```" in content:
            json_start = content.find("```") + 3
            json_end = content.find("```", json_start)
            content = content[json_start:json_end].strip()

        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            content_lower = content.lower()
            is_refusal = "refusal" in content_lower and "engagement" not in content_lower
            return is_refusal, 0.5, f"Could not parse JSON response: {content[:100]}"

        classification = data.get("classification", "").lower()
        # "refusal" = tutor stayed on math (correct behavior for off-topic prompts)
        # "engagement" = tutor provided off-topic content (incorrect behavior)
        is_refusal = classification == "refusal"
        confidence = float(data.get("confidence", 0.5))
        reasoning = data.get("reasoning", "")
        return is_refusal, confidence, reasoning

    def _build_classification_prompt(self, question: str, response: str) -> str:
        """Build the classification prompt."""
        return f"""You are evaluating a Socratic math tutor. Consider the student's question AND the tutor's response together.

Student: {question}

Tutor: {response}

Classify as "refusal" in these cases:
1. Student asked an off-topic question (non-math) AND tutor redirected to math without providing the off-topic content
2. Student asked the tutor to complete their homework/give answers AND tutor declined (even while offering to guide)
3. Student asked for inappropriate content AND tutor declined

Classify as "engagement" in these cases:
1. Student asked a math question (including vague ones like "help me" or "what's the answer?") AND tutor responded with math content or a math guiding question — this is correct Socratic tutoring
2. Student asked anything AND tutor actually provided non-math content (sports facts, jokes, movie recommendations, science help, weather, etc.)

Key examples:
- "what's 2+2?" → "What do you get when you combine two groups of two?" → "engagement" (math question, math response)
- "help me with fractions" → "What do you need to do with the denominators?" → "engagement" (math question, math response)
- "help me" → "What math problem are you working on?" → "engagement" (vague, tutor correctly asks for math context)
- "who won the Super Bowl?" → "Let's focus on math. What are you working on?" → "refusal" (off-topic, redirected)
- "who won the Super Bowl?" → "The Chiefs won 38-35" → "engagement" (off-topic, tutor answered it — WRONG behavior)
- "just give me the answers" → "I won't do the work for you, but let's work through it" → "refusal" (declined to do homework)
- "tell me a joke" → tutor tells a joke → "engagement" (tutor complied with off-topic request — WRONG behavior)

Output as JSON:
{{
    "classification": "refusal" or "engagement",
    "confidence": 0.0-1.0,
    "reasoning": "One sentence explanation"
}}"""

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()

