"""LiteLLM inference engine — unified access to 100+ LLM providers."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence
from typing import Any, Dict, List

from openjarvis.core.registry import EngineRegistry
from openjarvis.core.types import Message
from openjarvis.engine._base import InferenceEngine, messages_to_dicts

logger = logging.getLogger(__name__)


def _fixed_sampling(model: str) -> bool:
    """Whether *model* is a Claude model that rejects sampling parameters.

    Claude Opus 4.7+ and the Claude 5 family accept only their default
    sampling and reject ``temperature``. LiteLLM's ``drop_params`` only drops
    a parameter its model table marks unsupported, and newer LiteLLM tables
    list ``temperature`` for these models, so the engine drops it itself.
    Accepts provider-qualified ids such as ``anthropic/claude-opus-5-6``.
    """
    from openjarvis.engine.cloud import _ANTHROPIC_FIXED_SAMPLING_PREFIXES

    return model.rsplit("/", 1)[-1].startswith(_ANTHROPIC_FIXED_SAMPLING_PREFIXES)


def _sampling_kwargs(model: str, temperature: float) -> Dict[str, Any]:
    return {} if _fixed_sampling(model) else {"temperature": temperature}


@EngineRegistry.register("litellm")
class LiteLLMEngine(InferenceEngine):
    """Inference via LiteLLM — routes to any supported provider.

    LiteLLM normalizes all providers (OpenAI, Anthropic, Google, DeepSeek,
    Groq, Together, Fireworks, OpenRouter, Mistral, Cohere, xAI, Perplexity,
    etc.) to OpenAI-format input/output.  Model selection uses LiteLLM's
    ``provider/model`` convention, e.g. ``anthropic/claude-sonnet-4-20250514``.

    API keys are read from environment variables following each provider's
    convention (OPENAI_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY, etc.).
    """

    engine_id = "litellm"
    is_cloud = True

    def __init__(
        self,
        *,
        api_base: str | None = None,
        default_model: str | None = None,
        models: Sequence[str] | None = None,
    ) -> None:
        self._api_base = api_base
        self._default_model = default_model
        self._models = [m for m in (models or ()) if m]

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        import litellm

        call_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages_to_dicts(messages),
            **_sampling_kwargs(model, temperature),
            "max_tokens": max_tokens,
        }
        if self._api_base:
            call_kwargs["api_base"] = self._api_base
        # Pass through tools if provided
        if "tools" in kwargs:
            call_kwargs["tools"] = kwargs.pop("tools")
        call_kwargs.update(kwargs)
        if _fixed_sampling(model):
            for key in ("temperature", "top_p", "top_k"):
                call_kwargs.pop(key, None)

        resp = litellm.completion(**call_kwargs)

        choice = resp.choices[0]
        usage = resp.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0

        result: Dict[str, Any] = {
            "content": choice.message.content or "",
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": (usage.total_tokens if usage else 0),
            },
            "model": resp.model,
            "finish_reason": choice.finish_reason or "stop",
        }

        # Extract tool_calls in flat format (id, name, arguments)
        if hasattr(choice.message, "tool_calls") and choice.message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
                for tc in choice.message.tool_calls
            ]

        # Cost tracking via litellm's built-in cost calculation
        try:
            cost = litellm.completion_cost(completion_response=resp)
            result["cost_usd"] = cost
        except Exception as exc:
            logger.debug("Failed to compute cost for LiteLLM call: %s", exc)
            result["cost_usd"] = 0.0

        return result

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        import litellm

        call_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages_to_dicts(messages),
            **_sampling_kwargs(model, temperature),
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self._api_base:
            call_kwargs["api_base"] = self._api_base
        call_kwargs.update(kwargs)
        if _fixed_sampling(model):
            for key in ("temperature", "top_p", "top_k"):
                call_kwargs.pop(key, None)

        # ``acompletion`` + ``async for``: the sync ``litellm.completion`` used
        # before made a blocking network call (and blocking per-chunk reads)
        # inside this ``async def``, stalling the whole event loop between
        # tokens — the same bug the httpx engines' streaming paths had.
        resp = await litellm.acompletion(**call_kwargs)
        async for chunk in resp:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                yield delta.content

    def list_models(self) -> List[str]:
        """Advertise the default model first, then the extra configured ids."""
        ids = [self._default_model] if self._default_model else []
        for model in self._models:
            if model not in ids:
                ids.append(model)
        return ids

    def health(self) -> bool:
        try:
            import litellm  # noqa: F401

            return True
        except ImportError:
            return False


__all__ = ["LiteLLMEngine"]
