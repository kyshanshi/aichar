"""Reply advisor interface: queried twice by the reply pipeline, before and after generating a reply.

The emotion engine plugs in through this interface. The reply pipeline depends only on this protocol and degrades gracefully when no advisor is configured or when it raises."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from aichar.core.events import ChatRef, InboundMessage


@dataclass(frozen=True, slots=True)
class Advice:
    reply: bool = True  # False means skip replying to this message
    situation: str = ""  # Status summary appended to [Current situation] (may be empty)
    defer_s: float = 0.0  # Seconds to defer a direct chat reply; queued by the conversation layer without sending a refusal message


class ReplyAdvisor(Protocol):
    async def assess(self, msg: InboundMessage, context: str = "") -> Advice:
        """Called before generating a reply: update internal state from the message and advise how to respond.
        context: recent preceding lines ("speaker: text", one per line) for disambiguating intent."""
        ...

    async def after_reply(self, msg: InboundMessage, reply_text: str) -> None:
        """Called after the reply has actually been sent."""
        ...


class MemoryPort(Protocol):
    """Long-term memory interface; the reply pipeline depends only on this protocol."""

    async def recall(self, msg: InboundMessage, history: list) -> str:
        """Called before replying: return relevant memories formatted for the prompt, or an empty string if none."""
        ...

    async def after_message(self, chat: ChatRef) -> None:
        """Called after new messages are stored for a chat so the memory module can decide whether to consolidate."""
        ...


TOOL_COMMAND = "[[server]]"  # When the character outputs only this line, it requests a lookup of the owner's server


class ToolPort(Protocol):
    """Server lookup interface for the owner; the reply pipeline depends only on this protocol."""

    async def gather(self, msg: InboundMessage, history: list | None = None, force: bool = False) -> str:
        """Called before replying: query when needed and return a summary for the prompt, or an empty string otherwise.
        force=True when the character explicitly requested [[server]]."""
        ...

    def hint(self, msg: InboundMessage) -> str:
        """Hint line for the prompt when no lookup ran yet: output only [[server]] if a check is needed, or empty string if not applicable."""
        ...


class WebPort(Protocol):
    """Web access interface; the reply pipeline depends only on this protocol."""

    async def look(self, kind: str, arg: str) -> str:
        """kind is "search" (query) or "read" (URL). Returns a result block for the prompt, or an error explanation on failure without raising."""
        ...


class LifePort(Protocol):
    """Life rhythm interface (sleeping and waking); the reply pipeline depends only on this protocol."""

    async def gate(self, msg: InboundMessage, count: int, rows: list[dict]) -> str:
        """Decide whether to handle this turn now: "" for normal, "hold" if asleep, or "woken" if woken up."""
        ...

    async def on_replied(self, chat: ChatRef) -> None:
        """Called after the reply has actually been sent."""
        ...

    def situation(self) -> str:
        """One-line schedule note for the prompt, normally empty."""
        ...
