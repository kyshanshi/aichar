"""Assemble and start all modules. This is the only place that knows which concrete implementations are used."""
from __future__ import annotations

import asyncio


import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from aichar.character import PromptBuilder, load_persona
from aichar.conversation import ConversationService, guard
from aichar.core.clock import Clock, SystemClock
from aichar.core.config import Settings, load_settings, read_secret
from aichar.core.events import TransportStatus
from aichar.core.terms import set_terms
from aichar.event_bus import EventBus
from aichar.llm_router import LLMRouter, build_router
from aichar.observability import setup_logging
from aichar.storage import Database, LLMCallRepo, MemoryRepo, MessageRepo, StateRepo
from aichar.transport.base import Transport

if TYPE_CHECKING:
    from aichar.emotion import EmotionService
    from aichar.life import LifeService
    from aichar.tools import ToolService
    from aichar.work import WorkService

log = logging.getLogger("aichar.app")
PID_FILE = Path("data/aichar.pid")
BACKFILL_WAIT_S = 300  # Max time to wait after connecting for offline message backfill (including replies) before starting life rhythm


def build_transport(settings: Settings, bus: EventBus, clock: Clock) -> Transport:
    kind = settings.transport.kind
    if kind == "console":
        from aichar.transport.console import ConsoleTransport

        return ConsoleTransport(bus, clock)
    raise ValueError(f"unknown transport: {kind}")


@dataclass
class App:
    settings: Settings
    bus: EventBus
    clock: Clock
    db: Database
    transport: Transport
    router: LLMRouter
    conversation: ConversationService
    emotion: "EmotionService | None" = None
    life: "LifeService | None" = None
    tools: "ToolService | None" = None
    work: "WorkService | None" = None

    async def start(self) -> None:
        await self.db.migrate()
        # Conversation, life rhythm, and work tasks wait until the transport reports online (TransportStatus); see _on_status in build_app
        log.info("Core started transport=%s persona_file=%s", self.transport.name, self.settings.persona_file)

    async def stop(self) -> None:
        if self.work is not None:
            await self.work.close()
        if self.life is not None:
            await self.life.close()
        await self.conversation.close()
        await self.bus.drain()
        if self.emotion is not None:
            self.emotion.close()
        if self.tools is not None:
            await self.tools.aclose()
        await self.router.aclose()
        await self.db.close()
        log.info("Core stopped")

    def run(self) -> None:
        self.transport.run(self.start, self.stop)


def _self_look(persona) -> str:
    """Appearance prompt used when drawing itself: short persona appearance + config/appearance.md."""
    from pathlib import Path
    base = persona.identity + "; " + "; ".join(persona.appearance)
    f = Path("config/appearance.md")
    if f.exists():
        import re
        detail = re.sub(r"<!--.*?-->", "", f.read_text(encoding="utf-8"), flags=re.S).strip()
        return base + "\nDetailed looks (draw according to this):\n" + detail
    return base


def build_app(
    settings: Settings,
    *,
    clock: Clock | None = None,
    transport: Transport | None = None,
    router: LLMRouter | None = None,
) -> App:
    """clock, transport, and router accept test doubles for testing."""
    clock = clock or SystemClock(settings.timezone)
    bus = EventBus()
    db = Database(settings.database_url)
    transport = transport or build_transport(settings, bus, clock)
    router = router or build_router(settings.llm, LLMCallRepo(db), clock, settings.llm.switch_file)
    persona = load_persona(settings.persona_file)
    set_terms(me=persona.name, owner=persona.owner_title, who=persona.identity)
    emotion = None
    if settings.emotion.mode != "off":
        # Lazy-load the emotion module only when needed
        from aichar.emotion import EmotionService
        from aichar.emotion.engine import set_timezone

        set_timezone(settings.timezone)

        emotion = EmotionService(
            db_path=settings.emotion.db_path,
            clock=clock,
            owner_ids=dict(settings.owner_ids),
            owner_name=persona.owner_title or "the owner",
            router=router,
            mode=settings.emotion.mode,
            llm_appraisal=settings.emotion.llm_appraisal,
            appraise_all=settings.emotion.appraise_all,
        )
    memory = None
    if settings.memory.enabled:
        from aichar.memory import MemoryService
        from aichar.memory.embed import Embedder

        embedder = Embedder.load(settings.memory.embed_model_dir) if settings.memory.semantic else None
        memory = MemoryService(
            messages=MessageRepo(db),
            memories=MemoryRepo(db),
            state=StateRepo(db),
            router=router,
            clock=clock,
            config=settings.memory,
            persona_name=persona.name,
            owner_ids=dict(settings.owner_ids),
            owner_title=persona.owner_title,
            timezone=settings.timezone,
            embedder=embedder,
            relation=persona.owner_relation[0] if persona.owner_relation else "",
            # Observe-only group chats: only record segments where the character spoke
            quiet_groups={g for g, perm in settings.conversation.groups.items() if perm.watch and not perm.interject},
        )
    web = None
    if settings.web.enabled:
        from aichar.web import WebClient
        from aichar.web.service import WebService

        web = WebService(router=router, persona_name=persona.name, results=settings.web.results,
                         page_chars=settings.web.page_chars,
                         client=WebClient(timeout_s=settings.web.timeout_s, fallback_proxy=settings.web.fallback_proxy,
                                          tavily_key=read_secret(settings.web.tavily_key_env)))
        log.info("Web access enabled (search: %ssearch engine with fallback)",
                 "Tavily first, then " if read_secret(settings.web.tavily_key_env) else "")
    daily_jobs: list = []
    life = None
    if settings.life.enabled:
        if emotion is None:
            log.warning("life.enabled requires the emotion engine (emotion.mode cannot be off); life rhythm disabled")
        else:
            from aichar.life import DayPlanner, LifeService

            planner = None
            if settings.life.daily_plan:
                planner = DayPlanner(
                    state=StateRepo(db), router=router, persona=persona, memories=MemoryRepo(db),
                    timezone=settings.timezone, profile_path=settings.life.profile_file,
                )
            growth = None
            if settings.life.growth:
                from aichar.life.growth import Growth

                growth = Growth(path=settings.life.growth_file, router=router, memories=MemoryRepo(db), emotion=emotion,
                                persona_name=persona.name, core="; ".join(persona.personality),
                                timezone=settings.timezone)
            if settings.life.diary:  # Write diary
                from aichar.life.diary import DiaryWriter

                daily_jobs.append(DiaryWriter(router=router, state=StateRepo(db), memories=MemoryRepo(db),
                                              emotion=emotion, planner=planner, persona_name=persona.name,
                                              timezone_name=settings.timezone, hour=settings.life.diary_hour,
                                              base_chance=settings.life.diary_chance))
            life = LifeService(
                state=StateRepo(db), clock=clock, config=settings.life, emotion=emotion, memory=memory,
                owner_ids=dict(settings.owner_ids), owner_title=persona.owner_title, timezone=settings.timezone,
                planner=planner, web=web, growth=growth, daily=tuple(daily_jobs),
            )
    tools = None
    if settings.tools.enabled and any(s.resolved_url() for s in settings.tools.mcp.values()):
        from aichar.tools import ToolService

        tools = ToolService(config=settings.tools, router=router, owner_ids=dict(settings.owner_ids),
                            owner_title=persona.owner_title, persona_name=persona.name,
                            notes=memory.owner_notes if memory is not None else None)
        log.info("Server lookup enabled for the owner servers=%s",
                 ",".join(n for n, s in settings.tools.mcp.items() if s.resolved_url()))  # Log names only, never addresses
    rules = None
    if settings.conversation.owner_rules:
        from aichar.conversation.rules import OwnerRules

        rules = OwnerRules(path=settings.conversation.owner_rules_file, router=router, clock=clock,
                           owner_title=persona.owner_title, persona_name=persona.name, timezone=settings.timezone)
    if rules is not None and life is not None:
        life.bind_rules(rules)  # Owner-assigned "reach out to someone" tasks are executed by the life rhythm
    vision = None
    if settings.conversation.vision and hasattr(transport, "fetch_image") and router.has_route("image_describe"):
        from aichar.conversation.vision import Vision

        vision = Vision(router=router, fetch=transport.fetch_image)
    work = None
    if settings.work.enabled or settings.work.read_files:  # Work tasks: creating slides and documents; reading incoming files can be enabled independently
        from aichar.storage import WorkRepo
        from aichar.work import WorkService

        work = WorkService(repo=WorkRepo(db), router=router, clock=clock, config=settings.work,
                           owner_ids=dict(settings.owner_ids), owner_title=persona.owner_title,
                           persona_name=persona.name, timezone_name=settings.timezone, transport=transport,
                           life=life, emotion=emotion,
                           self_look=_self_look(persona))
    guard.set_mode(settings.conversation.injection_guard)
    conversation = ConversationService(
        bus=bus,
        transport=transport,
        router=router,
        messages=MessageRepo(db),
        prompts=PromptBuilder(persona, settings.conversation.max_reply_chars, dict(settings.owner_ids),
                              can_browse=web is not None),
        clock=clock,
        config=settings.conversation,
        state=StateRepo(db),
        advisor=emotion,
        memory=memory,
        life=life,
        tools=tools,
        web=web,
        vision=vision,
        rules=rules,
        embedder=memory._embedder if memory is not None else None,
        work=work,
    )
    if life is not None:
        life.bind(conversation)
    if work is not None:
        work.bind(conversation)

    async def _on_status(evt: TransportStatus) -> None:
        log.info("Transport status platform=%s online=%s", evt.platform, evt.online)
        conversation.transport_online = evt.online  # Avoid regenerating catch-up replies every 10 minutes while offline
        if evt.online:
            await conversation.start()
            if life is not None:  # If proactive outreach was missed while offline, re-evaluate right after reconnecting
                await life.on_online()
            asyncio.create_task(_after_online())

    async def _after_online() -> None:
        """Backfill offline messages before starting proactive outreach: backfill and send needed replies first, then start life rhythm and work tasks.
        If backfill exceeds BACKFILL_WAIT_S, start them anyway while backfill continues in the background."""
        if life is not None:
            await life.load()  # Load sleep schedule state first since immediate catch-up replies depend on whether the character is awake
        task = asyncio.create_task(_backfill())
        done, _ = await asyncio.wait({task}, timeout=BACKFILL_WAIT_S)
        if not done:
            log.warning("Offline message backfill exceeded %d s; starting life rhythm while backfill continues", BACKFILL_WAIT_S)
        try:  # Queued follow-up messages scheduled by the owner
            await conversation.say_queued()
        except Exception:
            log.exception("Failed to send queued follow-up messages (chat unaffected)")
        if life is not None:
            await life.start()
        if work is not None:
            await work.start()

    async def _backfill() -> None:
        """Backfill offline messages after connecting, and check for catch-up replies immediately if awake (otherwise wait until waking up)."""
        try:
            added = await conversation.backfill()
            if added and (life is None or life.awake):
                await conversation.catch_up()
        except Exception:
            log.exception("Startup offline message backfill failed (chat unaffected)")

    bus.subscribe(TransportStatus, _on_status)
    return App(settings, bus, clock, db, transport, router, conversation, emotion, life, tools, work)


def main(config_path: str = "config/settings.yaml") -> None:
    import os

    settings = load_settings(config_path)
    setup_logging(settings.logging.dir, settings.logging.level, settings.logging.keep_days, settings.timezone,
                  console_level="ERROR" if settings.transport.kind == "console" else "")
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    try:
        build_app(settings).run()
    finally:
        PID_FILE.unlink(missing_ok=True)
