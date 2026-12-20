"""Interface for model providers, and an implementation for OpenAI-compatible APIs.

Most services offer OpenAI's /chat/completions, so one implementation covers them.
To support another protocol, implement another Provider.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import httpx


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0  # Portion of prompt tokens served from cache


def cached_from_usage(usage: dict) -> int:
    """Most services report prompt_tokens_details.cached_tokens; some use prompt_cache_hit_tokens."""
    v = usage.get("prompt_cache_hit_tokens")
    if v is None:
        v = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


class LLMError(Exception):
    """Model call failure. retryable indicates retrying later may succeed (timeout, rate limit, server error)."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class Provider(Protocol):
    async def complete(
        self, *, model: str, messages: list[ChatMessage], max_tokens: int, temperature: float, timeout_s: float
    ) -> LLMResult: ...

    async def aclose(self) -> None: ...


class OpenAICompatProvider:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        proxy: str | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,  # Inject a mock HTTP transport in tests
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        # trust_env=False: ignore system HTTP_PROXY env vars so proxy usage is strictly config-driven
        self._client = httpx.AsyncClient(proxy=proxy, trust_env=False, transport=http_transport)

    async def complete(
        self, *, model: str, messages: list[ChatMessage], max_tokens: int, temperature: float, timeout_s: float,
        extra: dict | None = None,
    ) -> LLMResult:
        if not self._api_key:
            raise LLMError("no API key configured (check the variable in .env)", retryable=False)
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            **(extra or {}),
        }
        payload = {k: v for k, v in payload.items() if v is not None}  # extra_body: {temperature: null} leaves a parameter out
        try:
            resp = await self._client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=timeout_s,
            )
        except httpx.TimeoutException as e:
            raise LLMError(f"request timed out: {type(e).__name__}", retryable=True) from e
        except httpx.HTTPError as e:
            # Include the specific cause to distinguish DNS failures from connection errors;
            # usually transient DNS hiccups. httpx exception messages omit headers, so API keys are not leaked
            detail = str(e).replace("\n", " ")[:80]
            raise LLMError(f"network error: {type(e).__name__}" + (f" ({detail})" if detail else ""), retryable=True) from e

        if resp.status_code != 200:
            # Truncate long response bodies to aid debugging without flooding logs
            body = resp.text[:200].replace("\n", " ")
            retryable = resp.status_code in (408, 409, 429) or resp.status_code >= 500
            raise LLMError(f"HTTP {resp.status_code}: {body}", retryable=retryable)
        try:
            data = resp.json()
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response format: {type(e).__name__}", retryable=True) from e
        if not text.strip():
            raise LLMError("the model returned nothing", retryable=True)
        return LLMResult(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=cached_from_usage(usage),
        )

    async def aclose(self) -> None:
        await self._client.aclose()
