import asyncio

from fastapi import APIRouter, HTTPException

from ..models.tinker import TinkerAdapter
from ..schemas import (
    BaseModelChoice,
    ChatRequest,
    ChatResponse,
    DebugInfo,
    DemoChatRequest,
    DemoChatResponse,
    PromptType,
    TUTOR_SYSTEM_PROMPTS,
)

router = APIRouter(tags=["chat"])

_chat_adapter: TinkerAdapter | None = None

_demo_base_adapters: dict[BaseModelChoice, TinkerAdapter] = {}
_demo_custom_adapter: TinkerAdapter | None = None


def init_chat_adapter(custom: TinkerAdapter) -> None:
    """Set the primary chat adapter (called from app lifespan)."""
    global _chat_adapter
    _chat_adapter = custom


def init_demo_adapters(
    base: TinkerAdapter,
    custom: TinkerAdapter,
    large: TinkerAdapter | None = None,
) -> None:
    """Set the demo adapters (called from app lifespan)."""
    global _demo_custom_adapter
    _demo_base_adapters[BaseModelChoice.BASE] = base
    if large:
        _demo_base_adapters[BaseModelChoice.LARGE] = large
    _demo_custom_adapter = custom


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Process a tutoring chat request using the fine-tuned Tinker checkpoint
    with the minimal system prompt.
    """
    if not _chat_adapter:
        raise HTTPException(
            status_code=500,
            detail="Chat not initialized. Set TINKER_BASE_MODEL and TINKER_CHECKPOINT env vars and restart.",
        )

    system_prompt = TUTOR_SYSTEM_PROMPTS[PromptType.MINIMAL]

    try:
        response_text, policy_used = await _chat_adapter.generate_response(
            question=request.question,
            attempt=request.attempt,
            mode=request.mode,
            grade=request.grade,
            dont_reveal_answer=request.dont_reveal_answer,
            topic_tags=request.topic_tags,
            system_prompt_override=system_prompt,
        )

        return ChatResponse(
            response=response_text,
            refusal=False,
            debug=DebugInfo(selected_policy=policy_used),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")


@router.post("/chat/demo", response_model=DemoChatResponse)
async def chat_demo(request: DemoChatRequest) -> DemoChatResponse:
    """
    Side-by-side comparison endpoint.

    Sends the same prompt to a base model and a custom checkpoint in parallel
    via Tinker SamplingClient, returning both responses for comparison.
    Adapters are initialized at startup from TINKER_BASE_MODEL / TINKER_CHECKPOINT env vars.
    """
    if not _demo_base_adapters or not _demo_custom_adapter:
        raise HTTPException(
            status_code=500,
            detail="Demo mode not initialized. Set TINKER_BASE_MODEL and TINKER_CHECKPOINT env vars and restart.",
        )

    base_adapter = _demo_base_adapters.get(request.base_model)
    if not base_adapter:
        available = [k.value for k in _demo_base_adapters]
        raise HTTPException(
            status_code=400,
            detail=f"Base model '{request.base_model.value}' not configured. Available: {available}",
        )

    system_prompt = TUTOR_SYSTEM_PROMPTS[request.prompt_type]

    async def _generate(adapter: TinkerAdapter, label: str) -> ChatResponse:
        try:
            response_text, policy_used = await adapter.generate_response(
                question=request.question,
                attempt=request.attempt,
                mode=request.mode,
                grade=request.grade,
                dont_reveal_answer=request.dont_reveal_answer,
                topic_tags=request.topic_tags,
                system_prompt_override=system_prompt,
            )
            return ChatResponse(
                response=response_text,
                refusal=False,
                debug=DebugInfo(selected_policy=policy_used),
            )
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Error generating response from {label}: {str(e)}",
            )

    base_result, custom_result = await asyncio.gather(
        _generate(base_adapter, f"base model ({request.base_model.value})"),
        _generate(_demo_custom_adapter, "custom checkpoint"),
    )

    return DemoChatResponse(base=base_result, custom=custom_result)

