"""Unified clock.

All modules obtain the current time here instead of calling datetime.now() directly:
- The character's schedule follows its configured timezone, independent of the host OS timezone.
- Tests can inject FakeClock to fast-forward time."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Protocol
from zoneinfo import ZoneInfo

UTC = timezone.utc


class Clock(Protocol):
    def now(self) -> datetime:
        """Timezone-aware current time in the character's configured timezone."""
        ...

    def utcnow(self) -> datetime:
        """Timezone-aware current UTC time for database persistence."""
        ...

    async def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def __init__(self, tz_name: str = "UTC") -> None:
        self._tz = ZoneInfo(tz_name)

    def now(self) -> datetime:
        return datetime.now(self._tz)

    def utcnow(self) -> datetime:
        return datetime.now(UTC)

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)


class FakeClock:
    """Test clock: time advances only via advance() or sleep(), and sleep does not actually wait."""

    def __init__(self, start: datetime, tz_name: str = "UTC") -> None:
        if start.tzinfo is None:
            raise ValueError("FakeClock needs a start time with a time zone")
        self._tz = ZoneInfo(tz_name)
        self._now = start.astimezone(UTC)
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self._now.astimezone(self._tz)

    def utcnow(self) -> datetime:
        return self._now

    def advance(self, seconds: float = 0, **kwargs: float) -> None:
        self._now += timedelta(seconds=seconds, **kwargs)

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if seconds > 0:
            self.advance(seconds)
        await asyncio.sleep(0)
