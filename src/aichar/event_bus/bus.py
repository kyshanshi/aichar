"""In-process event bus.

- Subscribe by event type.
- An exception in one subscriber does not affect other subscribers or the publisher.
- publish() awaits all handlers; use publish_nowait() for fire-and-forget."""
from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any, Awaitable, Callable, TypeVar

log = logging.getLogger(__name__)
E = TypeVar("E")
Handler = Callable[[Any], Awaitable[None]]


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[type, list[Handler]] = defaultdict(list)
        self._tasks: set[asyncio.Task[None]] = set()
        self.handler_errors = 0  # Counters for monitoring

    def subscribe(self, event_type: type[E], handler: Callable[[E], Awaitable[None]]) -> None:
        self._subs[event_type].append(handler)

    async def publish(self, event: object) -> None:
        handlers = list(self._subs.get(type(event), ()))
        if not handlers:
            return
        results = await asyncio.gather(*(h(event) for h in handlers), return_exceptions=True)
        for h, r in zip(handlers, results):
            if isinstance(r, asyncio.CancelledError):
                raise r
            if isinstance(r, BaseException):
                self.handler_errors += 1
                log.error(
                    "Event handler failed event=%s handler=%s",
                    type(event).__name__,
                    getattr(h, "__qualname__", repr(h)),
                    exc_info=r,
                )

    def publish_nowait(self, event: object) -> None:
        """Publish in the background: returns immediately while handlers run in a background task."""
        task = asyncio.get_running_loop().create_task(self.publish(event))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """Wait for all background-published events to finish (used in shutdown and tests)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
            await asyncio.sleep(0)  # gather does not yield if every task is done already, and finished tasks would never be removed
