"""Transport interface.

The core depends only on this interface and internal events in aichar.core.events,
staying agnostic to whether the backend is a terminal or another platform. Switching platforms means implementing a new Transport.

Contract:
- On incoming messages, translate to InboundMessage and publish to the event bus.
- Publish TransportStatus on connect/disconnect; the core waits for online status before starting chat and routines.
- send() raises TransportError when the platform is unavailable, leaving error handling to the caller."""
from __future__ import annotations

from typing import Awaitable, Callable, Protocol

from aichar.core.events import OutboundMessage

Hook = Callable[[], Awaitable[None]]


class TransportError(Exception):
    """Raised when a message fails to send (disconnected, rejected, etc.)."""


class Transport(Protocol):
    name: str  # Platform name stored in ChatRef.platform

    async def send(self, message: OutboundMessage) -> int | None:
        """Send a message; return the platform message sequence ID if recall is supported, otherwise None."""
        ...

    # Optional: async def recall(self, chat, message_seq: int) -> bool to recall an outbound message (not supported in console)

    def run(self, on_start: Hook, on_stop: Hook) -> None:
        """Run blocking until process exit.

        The transport owns the event loop, calling on_start after startup (core initialization)
        and on_stop before shutdown (core cleanup). This supports frameworks with their own event loop while keeping the core loop-agnostic."""
        ...
