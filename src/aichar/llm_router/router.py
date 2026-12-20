"""Model router: picks models by task type, retries failures, falls back to backups, and logs usage and cost per call.

Focuses on reliable per-call accounting; budget caps and automatic tier downgrades are handled separately."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

from aichar.core.clock import Clock
from aichar.core.config import LLMConfig, ModelConfig, RouteConfig, read_secret
from aichar.core.terms import fill
from aichar.storage.repos import LLMCallRepo

from .provider import ChatMessage, LLMError, LLMResult, OpenAICompatProvider, Provider

log = logging.getLogger(__name__)


class AllModelsFailed(Exception):
    """All configured models for this task failed."""


@dataclass(frozen=True, slots=True)
class RoutedResult:
    text: str
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    cost: float


class LLMRouter:
    def __init__(
        self,
        *,
        config: LLMConfig,
        providers: dict[str, Provider],
        calls: LLMCallRepo,
        clock: Clock,
        backoff_base_s: float = 1.0,
        switch_file: str = "",
    ) -> None:
        self._cfg = config
        self._switch_file = switch_file  # Path to manual model override file; empty disables overrides
        self._switch_cache: tuple[float, dict[str, str]] = (-1.0, {})
        self._providers = providers
        self._calls = calls
        self._clock = clock
        self._backoff_base_s = backoff_base_s

    def has_route(self, task: str) -> bool:
        return task in self._cfg.routes

    def switched(self) -> dict[str, str]:
        """Models switched by hand.
        The file is {task: model}; changes take effect with the next call. If it cannot be read or names an unknown model, nothing is switched."""
        if not self._switch_file:
            return {}
        p = Path(self._switch_file)
        try:
            mtime = p.stat().st_mtime
        except OSError:
            return {}
        if self._switch_cache[0] == mtime:
            return self._switch_cache[1]
        try:
            data = json.loads(p.read_text(encoding="utf-8") or "{}")
        except (OSError, ValueError) as e:
            log.warning("Failed to read model override file %s: %s", p, e)
            data = {}
        out = {str(t): str(m) for t, m in (data.items() if isinstance(data, dict) else [])
               if m and str(m) in self._cfg.models and str(t) in self._cfg.routes}
        if out != self._switch_cache[1]:
            log.info("Model override: %s", out or "all from config")
        self._switch_cache = (mtime, out)
        return out

    def models_for(self, task: str) -> list[str]:
        """Ordered models to try for this task: manual override first, then configured models (deduplicated), falling back on errors."""
        route = self._cfg.routes[task]
        first = self.switched().get(task)
        return [first, *(m for m in route.models if m != first)] if first else list(route.models)

    @staticmethod
    def _cost(m: ModelConfig, r: LLMResult) -> float:
        return (r.prompt_tokens * m.price_in_per_mtok + r.completion_tokens * m.price_out_per_mtok) / 1_000_000

    async def complete(self, task: str, messages: list[ChatMessage]) -> RoutedResult:
        route: RouteConfig | None = self._cfg.routes.get(task)
        if route is None:
            raise AllModelsFailed(f"no route configured for task {task}")
        messages = [replace(m, content=fill(m.content)) if isinstance(m.content, str) else m for m in messages]

        last_error = ""
        for model_name in self.models_for(task):
            m = self._cfg.models[model_name]
            provider = self._providers[m.provider]
            retries = route.retries if m.retries is None else m.retries
            for attempt in range(retries + 1):
                started = time.monotonic()
                try:
                    result = await provider.complete(
                        model=m.model,
                        messages=messages,
                        max_tokens=route.max_tokens,
                        temperature=route.temperature,
                        timeout_s=m.timeout_s or route.timeout_s,
                        **({"extra": m.extra_body} if m.extra_body else {}),
                    )
                except LLMError as e:
                    latency = int((time.monotonic() - started) * 1000)
                    last_error = f"{model_name}: {e}"
                    await self._record(task, m, ok=False, latency_ms=latency, error=str(e))
                    log.warning("Model call failed task=%s model=%s attempt=%d err=%s", task, model_name, attempt + 1, e)
                    if not e.retryable:
                        break  # Non-retryable error (e.g. missing key, bad params); move straight to the next model
                    if attempt < retries:
                        await self._clock.sleep(self._backoff_base_s * (2**attempt))
                    continue

                latency = int((time.monotonic() - started) * 1000)
                cost = self._cost(m, result)
                await self._record(task, m, ok=True, latency_ms=latency, result=result, cost=cost)
                log.info(
                    "Model call succeeded task=%s model=%s in=%d cached=%d out=%d cost=%.6f latency=%dms",
                    task, model_name, result.prompt_tokens, getattr(result, "cached_tokens", 0),
                    result.completion_tokens, cost, latency,
                )
                return RoutedResult(result.text, model_name, result.prompt_tokens, result.completion_tokens, cost)

        raise AllModelsFailed(f"all models for task {task} failed, last error: {last_error}")

    async def _record(
        self,
        task: str,
        m: ModelConfig,
        *,
        ok: bool,
        latency_ms: int,
        result: LLMResult | None = None,
        cost: float = 0.0,
        error: str = "",
    ) -> None:
        try:
            await self._calls.add(
                task=task,
                provider=m.provider,
                model=m.model,
                ok=ok,
                prompt_tokens=result.prompt_tokens if result else 0,
                completion_tokens=result.completion_tokens if result else 0,
                cached_tokens=getattr(result, "cached_tokens", 0) if result else 0,
                cost=cost,
                latency_ms=latency_ms,
                error=error,
                created_at=self._clock.utcnow(),
            )
        except Exception:  # Usage logging failure must not disrupt replies
            log.exception("Failed to write model call record")

    async def aclose(self) -> None:
        for p in self._providers.values():
            await p.aclose()


def build_router(config: LLMConfig, calls: LLMCallRepo, clock: Clock, switch_file: str = "") -> LLMRouter:
    providers: dict[str, Provider] = {}
    for name, pc in config.providers.items():
        if not pc.api_key_env:  # Local service requiring no API key
            providers[name] = OpenAICompatProvider(base_url=pc.base_url, api_key="local", proxy=pc.proxy)
            continue
        key = read_secret(pc.api_key_env)
        if not key:
            log.warning("API key not configured for provider %s (env var %s is empty)", name, pc.api_key_env)
        providers[name] = OpenAICompatProvider(base_url=pc.base_url, api_key=key, proxy=pc.proxy)
    return LLMRouter(config=config, providers=providers, calls=calls, clock=clock, switch_file=switch_file)
