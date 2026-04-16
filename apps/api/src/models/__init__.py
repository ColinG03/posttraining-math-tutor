import os
from typing import Optional

from .base import ModelAdapter
from .ollama import OllamaAdapter
from .tinker import TinkerAdapter

# Global model adapter instance
_model_adapter: Optional[ModelAdapter] = None


def get_model_adapter() -> ModelAdapter:
    """Get the configured model adapter."""
    global _model_adapter

    if _model_adapter is None:
        model_type = os.getenv("MODEL_TYPE", "ollama")

        if model_type == "ollama":
            _model_adapter = OllamaAdapter()
        else:
            # Default to Ollama
            _model_adapter = OllamaAdapter()

    return _model_adapter


def set_model_adapter(adapter: ModelAdapter) -> None:
    """
    Set a custom model adapter (useful for testing).
    """
    global _model_adapter
    _model_adapter = adapter


__all__ = ["ModelAdapter", "OllamaAdapter", "TinkerAdapter", "get_model_adapter", "set_model_adapter"]

