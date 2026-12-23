"""Console transport for direct chat with the character in a terminal.

Generated files and images are not opened automatically; only their saved paths are printed."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from uuid import uuid4

from aichar.core.clock import Clock
from aichar.core.terms import fill
from aichar.core.events import ChatRef, InboundMessage, OutboundMessage, Segment, TransportStatus
from aichar.event_bus import EventBus

from .base import Hook


class ConsoleTransport:
    name = "console"

    def __init__(self, bus: EventBus, clock: Clock, user_name: str = "You") -> None:
        self._bus = bus
        self._clock = clock
        self._user_name = user_name
        self._run = uuid4().hex[:8]  # message ids must not repeat after a restart, or they are taken for duplicates
        self._seq = 0

    async def send(self, message: OutboundMessage) -> None:
        print(f"\n{fill('$ME')}> {message.text}\nYou> ", end="", flush=True)

    async def send_file(self, chat: ChatRef, path: str, name: str = "") -> bool:
        print(f"\n[file] {Path(path).resolve()}\nYou> ", end="", flush=True)
        return True

    async def send_image(self, chat: ChatRef, path: str) -> bool:
        print(f"\n[image] {Path(path).resolve()}\nYou> ", end="", flush=True)
        return True

    def run(self, on_start: Hook, on_stop: Hook) -> None:
        try:
            asyncio.run(self._main(on_start, on_stop))
        except KeyboardInterrupt:
            pass

    async def _main(self, on_start: Hook, on_stop: Hook) -> None:
        await on_start()
        await self._bus.publish(TransportStatus(self.name, True))
        print("Console mode: type to chat with the character, /quit to exit.\nYou> ", end="", flush=True)
        chat = ChatRef(self.name, "private", "console-user")
        try:
            while True:
                line = await asyncio.to_thread(sys.stdin.readline)
                if not line or line.strip() == "/quit":
                    break
                text = line.strip()
                if not text:
                    print("You> ", end="", flush=True)
                    continue
                self._seq += 1
                self._bus.publish_nowait(
                    InboundMessage(
                        chat=chat,
                        sender_id="console-user",
                        sender_name=self._user_name,
                        segments=(Segment.text(text),),
                        mentioned_me=True,
                        platform_msg_id=f"{self._run}-{self._seq}",
                        sent_at=self._clock.now(),
                    )
                )
        finally:
            await self._bus.drain()
            await on_stop()
