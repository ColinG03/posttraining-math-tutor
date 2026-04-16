"""Simulated student implementation for tutoring conversations."""

import sys
from pathlib import Path
from typing import List, Optional

try:
    from .prompts import build_student_system_prompt
    from .response_generation import (
        check_if_solved,
        clean_student_response,
    )
    from .llm_judge_types import ModelProvider, ConversationMessage
except ImportError:
    script_dir = Path(__file__).resolve().parent
    packages_dir = script_dir.parent.parent.parent
    if str(packages_dir) not in sys.path:
        sys.path.insert(0, str(packages_dir))
    from eval.llm_judge.prompts import build_student_system_prompt
    from eval.llm_judge.response_generation import (
        check_if_solved,
        clean_student_response,
    )
    from eval.llm_judge.llm_judge_types import ModelProvider, ConversationMessage


class SimulatedStudent:
    """Simulated student that wraps a ModelProvider for generating student responses."""
    
    def __init__(
        self,
        provider: ModelProvider,
        student_profile: str,
        student_prompt_version: str = "current",
    ):
        self.provider = provider
        self.student_profile = student_profile
        self.student_prompt_version = student_prompt_version

    def _build_system_prompt(self, problem: str, seed_error: Optional[str] = None) -> str:
        """Build the system prompt for the student, optionally injecting a seed error."""
        base_prompt = build_student_system_prompt(
            student_profile=self.student_profile,
            problem=problem,
            version=self.student_prompt_version,
        )
        
        if seed_error:
            error_instruction = f"""

# Initial Misconception
You have a specific misconception about this problem: {seed_error}
Your first message should reflect this misconception. Start by expressing confusion or making an error related to: {seed_error}
After your first message, you can respond naturally based on the tutor's guidance, but your initial response should be based on this misconception.
"""
            return base_prompt + error_instruction
        
        return base_prompt
    
    async def generate_student_turn(
        self,
        problem: str,
        history: List[ConversationMessage],
        seed_error: Optional[str] = None,
        temperature: float = 0.9,
        max_tokens: int = 8192,
        debug: bool = False,
        log_buffer: Optional[List[str]] = None,
    ) -> tuple[str, Optional[str], bool]:
        """Generate a student turn response.
        
        Returns:
            Tuple of (content, thinking, solved)
        """
        if debug:
            debug_msg = f"\nDEBUG (generate_student_turn): Received history with {len(history)} messages"
            if log_buffer is not None:
                log_buffer.append(debug_msg)
            else:
                print(debug_msg)
            for i, msg in enumerate(history):
                debug_msg = f"  History[{i}]: role={msg.role}, turn={msg.turn}, content_len={len(msg.content)}"
                if log_buffer is not None:
                    log_buffer.append(debug_msg)
                else:
                    print(debug_msg)
        
        system_prompt = self._build_system_prompt(problem, seed_error)
        
        student_content, student_thinking = await self.provider.generate_response(
            system_prompt=system_prompt,
            conversation_history=history,
            temperature=temperature,
            max_tokens=max_tokens,
            role="student",
            debug=debug,
            log_buffer=log_buffer,
        )
        
        student_solved = check_if_solved(student_content)
        cleaned_response = clean_student_response(student_content)
        
        return cleaned_response, student_thinking, student_solved
