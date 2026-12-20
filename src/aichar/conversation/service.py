"""Turn-based reply pipeline: persist inbound immediately -> coalesce burst messages -> emotion/memory -> generate and send with staleness checks.

Module layout: shared imports and constants live in common.py; draft review, legacy checks, recall, owner commands, catch-up, and media handling
(reviewing / self_recall / owner / catchup / media) are split into mixins inherited by ConversationService."""
from __future__ import annotations

from .common import *  # noqa: F401,F403
from .common import __all__ as _common_names  # noqa: F401  (re-exported for backwards compatibility)
from .reviewing import ReviewMixin
from .self_recall import SelfRecallMixin
from .owner import OwnerMixin
from .catchup import CatchUpMixin
from .media import MediaMixin
from .style import draw_promise, drop_dead_talk, drop_dead_thought, fake_draw_note, recall_claim, trim_look

RECALL_ONLY_NOTE = ("[Rewrite] You only took a message back and said nothing else. Taking something back always needs the corrected message after it; otherwise they just see a message vanish and you with it. "
                    "Do not take anything back this time, just answer what they said. Output only the message to send, without [[recall]].")


CMD_ONLY_NOTE = ("[Rewrite] You only wrote a [[...]] command and said nothing, so they would get no message at all. "
                 "Just answer what they said this time. Output only the message to send, without any [[...]] command.")


# Conditional, negated, or retracted phrasing: verify even if a command was emitted
_CONDITIONAL = re.compile(r"(?i)\bif\b|\bin case\b|\bonce\b|\bwhen(?:ever)?\b|\bunless\b|\buntil\b|\bafter\b|\bas soon as\b|\b(?:don'?t|do not|never)\b|\bnever ?mind\b|\bnot yet\b|\blater\b|\bnext time\b|\bno need\b|\bforget it\b|\bhold off\b")
_TAKE_BACK = re.compile(r"(?i)\b(?:unsen[dt]|recall(?:ed|ing)?)\b|\b(?:delet(?:e|ed|ing)|remov(?:e|ed|ing)|t(?:ake|ook|aking))\b[^.\n]{0,24}\b(?:messages?|msgs?|texts?|that|it|one|back)\b")
_EXCUSE = re.compile(r"(?i)\btypo\b|\bmistype|\bmisclick|\bslipped\b|\b(?:wrong|by accident|accidentally|by mistake|oops)\b|\bresent\b")
_OWES = re.compile(r"(?i)\b(?:haven'?t|didn'?t|not) (?:finish(?:ed)?|start(?:ed)?|got(?:ten)? (?:around )?to|get (?:around )?to|done)\b[^.\n]{0,20}\b(?:draw\w*|sketch\w*|paint\w*|picture|doodle|it)\b"
                   r"|\bstill (?:drawing|sketching|painting|working on (?:it|the (?:drawing|sketch|painting|picture)))|\balmost (?:done|finished) (?:drawing|sketching|painting|with (?:it|the))")
_PIC_ASK = re.compile(r"(?i)\bdraw\w*|\bsketch\w*|\bpaint\w*|\bpictures?\b|\bpics?\b|\bphotos?\b|\bdoodle|\b(?:done|ready|finished)\b")
# Explicit unmet condition: never execute on the spot without asking the model (e.g. "tell him after NeMo replies" can trip up the verifier model)
_NOT_YET = re.compile(r"(?is)^(?!.*\b(?:ask|check with|see with) (?:\w+ ){1,2}(?:if|when|whether)\b).*?\b(?:if|in case|once|when(?:ever)?|after|as soon as|until)\b[^.\n]{0,30}"
                      r"\b(?:comes?|repl(?:y|ies)|answers?|asks?|writes?|texts?|says?|messages?|mentions?|shows? up|gets? back|calls?)\b")
NOT_NOW = ("$OWNER does not want this done now (it depends on something that has not happened, or you were told not to, or it was taken back). Send nothing and write no [[...]] command. "
           "A short “ok” is enough; do not say you sent it or told anyone.")


class ConversationService(ReviewMixin, SelfRecallMixin, OwnerMixin, CatchUpMixin, MediaMixin):
    def __init__(
        self,
        *,
        bus: EventBus,
        transport: Transport,
        router: LLMRouter,
        messages: MessageRepo,
        prompts: PromptBuilder,
        clock: Clock,
        config: ConversationConfig,
        rng: random.Random | None = None,
        advisor: ReplyAdvisor | None = None,
        memory: MemoryPort | None = None,
        state: StateRepo | None = None,
        life: LifePort | None = None,
        tools: ToolPort | None = None,
        web: WebPort | None = None,
        vision=None,  # conversation.vision.Vision: image description
        rules=None,  # conversation.rules.OwnerRules: standing rules set by the owner
        embedder=None,  # memory.embed.Embedder: semantic check for repeated utterances
        work=None,  # work.WorkService: work tasks (decks, docs) and reading incoming files
    ) -> None:
        self._work = work
        self._embedder = embedder
        self._rules = rules
        self._vision = vision
        self._web = web
        self._advisor = advisor
        self._memory = memory
        self._life = life
        self._tools = tools
        self._bus = bus
        self._transport = transport
        self._router = router
        self._messages = messages
        self._prompts = prompts
        self._clock = clock
        self._cfg = config
        self._rng = rng or random.Random()
        self._started = False
        self._start_lock = asyncio.Lock()
        self._turns = TurnBuffer(messages, state, clock, config, self._process_turn, self.mode_for, self._after_message)
        self._state = state
        self._gen_failed = False  # All models failed during reply generation this turn (distinguishes failure from intentionally skipping)
        self._turnlog = turnlog.TurnLog(config.turn_log_dir, config.turn_log_days)  # Per-turn reply log
        # Interject rate-limit state: group -> last interject timestamp; group -> (date, daily_count); in-memory only, reset on restart
        self._interject_last: dict[str, float] = {}
        self._interject_day: dict[str, tuple[str, int]] = {}
        self._interject_tried: dict[str, float] = {}  # group -> timestamp of last interject-consideration model call
        self._talking: dict[str, tuple[float, str]] = {}  # group -> (timestamp of last message in group, who it was replying to)
        self._link_cache: dict[str, str] = {}  # incoming URL -> fetched page content
        self._bg: set[asyncio.Task] = set()  # Background tasks (delayed report to owner when a contacted person replies)
        self._backfilled = False  # Whether offline messages have been backfilled since startup
        self.transport_online = True  # Whether transport is connected (updated by app via TransportStatus); catch-up skips model calls while offline
        bus.subscribe(InboundMessage, self.handle)
        bus.subscribe(MessageRecalled, self.on_recall)
        self._recalled: set[tuple[str, str]] = set()  # (chat_id, seq): messages recalled by peers
        self._sent_seqs: dict[str, list[int]] = {}  # chat_id -> sequence IDs of just-sent message parts (populated by _send_parts, consumed by _record)
        self._mine: dict[str, dict] = {}  # chat_id -> character's last reply {pid, seqs, at, text} for recall
        self._mine_recent: dict[str, list[dict]] = {}  # chat_id -> replies sent within the last two minutes
        self._last_in: dict[str, float] = {}  # chat_id -> timestamp of latest peer message; earlier self messages count as seen and cannot be recalled
        self._sent_since: dict[str, float] = {}  # chat_id -> timestamp when the first part of this reply was sent
        self._insight_recall: dict[str, str] = {}  # chat_id -> prefix of the message the think-first pass decided to recall this turn
        self._blocked: dict[str, list[dict]] = {}  # chat_id -> lines recently blocked by draft review [{at, where, why}]

    def called(self, msg: InboundMessage) -> bool:
        """Check whether a group message addresses the character: @mention, direct reply, or (if enabled) mentioning its name."""
        return msg.mentioned_me or (self._cfg.name_is_a_call and orders_mod.mentions(self._prompts.persona.name, msg.text))

    def mode_for(self, msg: InboundMessage) -> str:
        """Decide how to handle an incoming message:
        reply    reply to it
        consider not addressed, but interjecting is allowed in this group: store and let the emotion engine decide
        listen   listen only (store for context and memory)
        ignore   drop completely without storing"""
        if self._muted(msg):
            return "listen"  # Muted by owner: store without replying
        if msg.chat.chat_type == "private":
            return "reply" if (msg.sender_is_friend or self._cfg.private_reply == "everyone") else "ignore"
        perm = self._cfg.groups.get(msg.chat.chat_id)
        if perm is None or not perm.watch:
            return "ignore"  # No group read permission: ignore completely, even on @mentions, and do not store
        if self._rules is not None and self._rules.group_silenced():
            # Owner set group silence: reply only to direct @mentions or replies; ignore name mentions, follow-ups, and interjects
            return "reply" if msg.mentioned_me else "listen"
        if not perm.interject:
            # Listen-only group (no interjecting)
            # Reply only to direct @mentions or replies; ignore name mentions and active-chat continuation
            return "reply" if msg.mentioned_me else "listen"
        if self.called(msg):
            return "reply"
        talked = self._talking.get(msg.chat.key)
        if (talked and talked[1] == msg.sender_id
                and self._clock.utcnow().timestamp() - talked[0] < self._cfg.continue_window_s):
            return "reply"  # Active conversation with the character: follow-up messages count as addressed to it
        return "consider"

    def _muted(self, msg: InboundMessage) -> bool:
        if self._rules is None or not hasattr(self._rules, "muted"):
            return False
        if self._prompts.is_owner(msg.chat.platform, msg.sender_id):
            return False
        try:
            return self._rules.muted(msg.sender_id)
        except Exception:
            log.exception("Failed to check mute standing rule; assuming not muted")
            return False

    async def handle(self, msg: InboundMessage) -> None:
        new_trace()
        self._note_seen(msg.chat)
        # Sanitize incoming text that could spoof internal system markers
        clean = tuple(Segment(s.type, {**s.data, "text": actions_mod.neutralize(str(s.data.get("text") or ""))})
                      if s.type == "text" else s for s in msg.segments)
        if clean != tuple(msg.segments):
            log.info("Sanitized marker/injection-like pattern in incoming message chat=%s", msg.chat.key)
            msg = dataclasses.replace(msg, segments=clean)
        if msg.chat.chat_type == "private" and self._state is not None:
            await self._note_order_reply(msg)
        mode = self.mode_for(msg)
        if mode == "ignore":
            return
        if mode == "reply" and not msg.mentioned_me:
            msg = dataclasses.replace(msg, mentioned_me=True)  # Name mention counts as addressing the character for downstream logic
        await self._turns.receive(msg, mode)

    async def start(self) -> None:
        async with self._start_lock:
            if not self._started and not self._turns.closed:
                await self._turns.restore()
                self._started = True

    async def close(self) -> None:
        await self._turns.close()

    @staticmethod
    def _urgent(msg: InboundMessage) -> bool:
        return bool(re.search(r"(?i)\burgent|\bemergency\b|\bhelp me\b|\basap\b|\bright now\b|\bsos\b|\bsomething (?:bad )?happened\b|\bneed (?:you|help) now\b", msg.text))

    def _live(self, batch: list[Entry]) -> list[Entry]:
        """Filter out messages already recalled by the peer."""
        return [e for e in batch if (e.msg.chat.key, e.msg.platform_msg_id) not in self._recalled]

    def _merged(self, batch: list[Entry]) -> InboundMessage:
        live = self._live(batch) or batch[-1:]
        return dataclasses.replace(
            live[-1].msg,
            segments=(Segment.text("\n".join(e.msg.text for e in live)),),
            mentioned_me=any(e.mode == "reply" for e in live),
        )

    async def _process_turn(self, batch: list[Entry]) -> list[Entry]:
        new_trace()
        if all(e.mode == "listen" for e in batch) or not self._live(batch):
            return batch  # Only listen-only messages remain, or the peer recalled everything in this turn
        msg = self._merged(batch)
        unprompted = not msg.mentioned_me
        if unprompted and (self._advisor is None or not self._interject_allowed(msg.chat.key)):
            return batch
        woken = False
        if self._life is not None:
            try:
                verdict = await self._life.gate(
                    msg, len(batch), TurnBuffer._entry_rows([e for e in batch if e.mode == "reply"]))
            except Exception:
                log.exception("Life-rhythm gate failed; treating character as awake")
                verdict = ""
            if verdict == "hold" or (verdict == "woken" and unprompted):
                return batch  # Asleep: message is saved for after waking up; never interject in groups if woken at night
            woken = verdict == "woken"
        history = await self._messages.recent_before(msg.chat, batch[0].stored_id, self._cfg.history_turns)
        # Skip replying only on clear sign-offs right after a non-question from the character, not by message length alone
        # Skip replying if the peer only sent bare acknowledgments (e.g. "ok", "got it", "sure") after the character's last message
        last_own = next((i for i in range(len(history) - 1, -1, -1) if history[i].role == "assistant"), None)
        if (msg.chat.chat_type == "private" and last_own is not None
                and not re.search(r"\?", history[last_own].text)
                and 0 <= (self._clock.utcnow() - history[last_own].created_at).total_seconds() < 300
                and all(_is_ack(h.text) for h in history[last_own + 1:]) and _is_ack(msg.text)):
            return batch
        resuming_defer = msg.chat.chat_type == "private" and msg.chat.key in self._turns.due
        if resuming_defer:
            # due is persisted after the first evaluation; recovery after restart must not re-apply the same emotion event
            advice = Advice(situation="[Reply timing] You are picking up messages you had put off for a moment. No need to explain again that you wanted some time alone.")
        else:
            try:
                ctx = "\n".join(f"{h.sender_name or ('You' if h.role == 'assistant' else 'Them')}: {h.text[:150]}"
                                for h in history[-4:] if h.text.strip())
                advice = (await self._ask_advisor(msg, ctx) if not unprompted
                          else await self._advisor.assess(msg, context=ctx))
            except Exception:
                log.exception("Interject advisor failed; listening only this turn")
                return batch
        if not advice.reply:
            return batch
        if unprompted:
            self._interject_tried[msg.chat.key] = self._clock.utcnow().timestamp()
        if (msg.chat.chat_type == "private" and not self._urgent(msg) and not woken
                and (advice.defer_s > 0 or msg.chat.key in self._turns.due)):
            log.info("Deferring reply chat=%s seconds=%.0f", msg.chat.key, advice.defer_s)
            batch = await self._turns.defer(batch, advice.defer_s, self._urgent)
            msg = self._merged(batch)
            # Do not re-evaluate the same emotion event or defer again; do not treat state from two minutes ago as a hard command
            advice = Advice(situation="[Reply timing] You waited a little and answer these messages now. No need to explain again that you wanted some time alone.")
        elif msg.chat.chat_type == "private" and not woken and not resuming_defer:
            late = self._slow_start(msg, history)
            if late > 0:
                # Simulate not staring at the phone nonstop: sometimes delay noticing a message after a gap; follow-ups merge into the same turn
                log.info("Delayed noticing message chat=%s seconds=%.0f", msg.chat.key, late)
                batch = await self._turns.defer(batch, late, self._urgent)
                msg = self._merged(batch)
                advice = dataclasses.replace(advice, situation="\n".join(x for x in (
                    advice.situation, "[Reply timing] You only saw these messages after a while. Just pick them up naturally, no need to explain the delay.") if x))
        log.info("Processing turn chat=%s messages=%d", msg.chat.key, len(batch))
        # Image description: always run in direct chat; in groups, run only when addressed (@mention, reply, active chat), not when interjecting
        if not unprompted:
            batch = await self._read_files(await self._see_images(batch))
            msg = self._merged(batch)
        links = "" if unprompted else await self._links_note(msg)
        # Check if this is a work task request (decks, docs): accept, clarify, or decline per rules and inject guidance into the prompt
        work_note = await self._work_note(msg, history, unprompted)
        if work_note:
            advice = dataclasses.replace(advice, situation="\n".join(x for x in (advice.situation, work_note) if x))
        # If the peer sends more messages while generating/typing, merge and rethink up to two times
        for attempt in range(3):
            # Peer sent a burst of messages this turn: read them all before composing one reply
            many = sum(1 for e in batch if e.mode == "reply")
            this_advice = advice if many < 2 or unprompted else dataclasses.replace(
                advice, situation="\n".join(x for x in (advice.situation, MANY_NOTE.format(n=many)) if x))
            if links:
                this_advice = dataclasses.replace(
                    this_advice, situation="\n".join(x for x in (this_advice.situation, links) if x))
            sent = await self._reply(msg, history, this_advice, unprompted=unprompted,
                                     stale=(lambda: self._turns.extended(batch) or self._live(batch) != batch)
                                     if attempt < 2 else None)
            if sent is None:
                log.info("Peer sent follow-up (or recalled); merging and rethinking chat=%s", msg.chat.key)
                batch = await self._turns.settle(msg.chat.key)
                if not batch or not self._live(batch):
                    return batch  # Peer recalled all messages in this turn: skip replying
                batch = self._live(batch)
                msg = self._merged(batch)
                if unprompted and msg.mentioned_me:
                    unprompted = False
                    advice = Advice(situation="[Reply timing] They just added a message calling you directly, so answer the whole turn; this is not you interjecting.")
                if not unprompted:
                    batch = await self._read_files(await self._see_images(batch))
                    msg = self._merged(batch)
                    links = await self._links_note(msg)
                if not work_note:  # Handle a work task mentioned in a follow-up message without duplicating one already processed
                    work_note = await self._work_note(msg, history, unprompted)
                    if work_note:
                        advice = dataclasses.replace(
                            advice, situation="\n".join(x for x in (advice.situation, work_note) if x))
                continue
            if sent and unprompted:
                self._note_interject(msg.chat.key)
            break
        return batch

    def _slow_start(self, msg: InboundMessage, history: list) -> float:
        """Decide whether to delay noticing this turn; returns delay in seconds (0 = immediate). Never delays during active chat, urgent messages, or urgent questions."""
        cfg = self._cfg
        if cfg.slow_start_chance <= 0 or self._urgent(msg):
            return 0.0
        last_own = next((h for h in reversed(history) if h.role == "assistant"), None)
        if last_own is not None and (self._clock.utcnow() - last_own.created_at).total_seconds() < cfg.slow_start_gap_s:
            return 0.0  # Active conversation: notice messages immediately
        if self._rng.random() >= cfg.slow_start_chance:
            return 0.0
        return self._rng.uniform(cfg.slow_start_min_s, max(cfg.slow_start_min_s, cfg.slow_start_max_s))

    def _interject_allowed(self, key: str) -> bool:
        now = self._clock.utcnow().timestamp()
        if now - self._interject_last.get(key, 0.0) < self._cfg.interject_cooldown_s:
            return False
        if now - self._interject_tried.get(key, -1e12) < self._cfg.interject_attempt_cooldown_s:
            return False
        day, count = self._interject_day.get(key, ("", 0))
        return not (day == f"{self._clock.now():%Y-%m-%d}" and count >= self._cfg.interject_max_per_day)

    def _note_interject(self, key: str) -> None:
        today = f"{self._clock.now():%Y-%m-%d}"
        day, count = self._interject_day.get(key, ("", 0))
        self._interject_day[key] = (today, count + 1 if day == today else 1)
        self._interject_last[key] = self._clock.utcnow().timestamp()

    async def _after_message(self, chat) -> None:
        if self._memory is None:
            return
        try:
            await self._memory.after_message(chat)
        except Exception:
            log.exception("Memory after_message failed (chat unaffected)")

    async def _recall(self, msg: InboundMessage, history: list) -> str:
        if self._memory is None:
            return ""
        try:
            return await self._memory.recall(msg, history)
        except Exception:
            log.exception("Memory recall failed; replying without memory")
            return ""

    def _tidy(self, msg: InboundMessage, text: str) -> str:
        """Clean model output for sending: strip commands, placeholder tags, and action descriptions, then format by length."""
        raw = orders_mod.strip_orders(strip_commands(self._drop_recalls(msg.chat, text, "reply", msg.text)))
        if orders_mod.has_placeholder(raw):
            log.info("Stripped self-typed placeholder tag like [image] chat=%s", msg.chat.key)
        reply = clean_reply(orders_mod.drop_placeholders(orders_mod.drop_role_play(raw)),
                            self._prompts.persona.name, self._cfg.max_reply_chars)
        turnlog.changed("tidied", text, reply)
        return reply

    @staticmethod
    def _is_skip(reply: str) -> bool:
        return reply.strip() == SKIP_TOKEN or reply.strip("() .") == "skip"

    async def _no_fake_draw(self, msg: InboundMessage, prompt: list, reply: str) -> str:
        """When a reply promises to draw something without an active task or newly accepted work task this turn, rewrite once and strip any remaining lines."""
        if await self._draw_backed(msg.chat, msg.sender_id, prompt):
            return reply
        log.info("Blocked unbacked drawing promise chat=%s claim=%s", msg.chat.key, draw_promise(reply))
        persona = self._prompts.persona.name
        retry = [*prompt[:-1], ChatMessage(prompt[-1].role, f"{prompt[-1].content}\n{fake_draw_note(reply)}")]
        try:
            again = clean_reply(strip_commands((await self._router.complete(TASK_CHAT_REPLY, retry)).text),
                                persona, self._cfg.max_reply_chars)
        except AllModelsFailed:
            again = ""
        if again and not draw_promise(again) and again.strip() != SKIP_TOKEN:
            turnlog.changed("promised a drawing without taking one on", reply, again)
            return again
        kept = "\n".join(ln for ln in (again or reply).splitlines() if ln.strip() and not draw_promise(ln))
        turnlog.changed("promised a drawing without taking one on (lines removed)", reply, kept)
        return kept

    async def _draw_backed(self, chat: ChatRef, sender_id: str, prompt: list) -> bool:
        """Verify whether a promise to draw or send a finished drawing has a real backing task, including replies to the owner."""
        if self._work is None or "[Work]" in prompt[-1].content or re.search(r"You started (?:drawing|taking)", prompt[-1].content):
            return True
        try:
            return await self._work.has_open(chat, sender_id)
        except Exception:
            log.exception("Failed to check active work tasks; skipping guard")
            return True

    async def _drop_fake_draw(self, chat: ChatRef, sender_id: str, prompt: list, reply: str) -> str:
        """Final pre-send guard: strip lines promising to draw or send a missing image when no task exists (applies to draft-review rewrites and proactive messages)."""
        if not draw_promise(reply) or await self._draw_backed(chat, sender_id, prompt):
            return reply
        kept = "\n".join(ln for ln in reply.splitlines() if ln.strip() and not draw_promise(ln))
        log.info("Stripped unbacked drawing/resend claim chat=%s claim=%s", chat.key, draw_promise(reply))
        turnlog.changed("promised a drawing without taking one on (removed before sending)", reply, kept)
        return kept

    async def _live_history(self, chat: ChatRef, sender_id: str, history: list) -> list:
        """Filter chat history shown to the model: when no drawing task is active, hide the character's old promises ("will draw", "still drawing", "will send later") without modifying stored records.
        Prevents the think-first pass and reply generator from repeatedly latching onto abandoned drawing promises across turns."""
        if self._work is None:
            return history
        try:
            if await self._work.has_open(chat, sender_id):
                return history
        except Exception:
            log.exception("Failed to check active work tasks; leaving history unchanged")
            return history
        out = []
        for h in history:
            if h.role == "assistant":
                text = drop_dead_talk(h.text)
                if not text.strip():
                    continue
                if text != h.text:
                    h = dataclasses.replace(h, text=text)
            out.append(h)
        return out

    def _recall_fact(self, msg: InboundMessage, history: list) -> str:
        """When the peer mentions a message recall, inject the factual recall record."""
        if not _TAKE_BACK.search(msg.text):
            return ""
        if re.search(r"(?i)\b(?:can|could|will|would) you\b|\bplease\b|\byou (?:should|need to|have to|better)\b|^\s*(?:just |then )?(?:unsend|delete|recall|remove|take)\b", msg.text):
            return "[About deleting messages] They want you to delete something you sent. You cannot delete messages right now: say so honestly (they have seen it anyway). Do not claim you deleted it and do not answer as if you refused."
        mine = sum(1 for h in history if h.role == "assistant" and RECALLED_TEXT in h.text)
        return ("[About deleting messages] You cannot delete messages right now. " + (f"In the recent log you deleted {mine} (what was in them is gone, do not make it up). " if mine else
                "In the recent log you have not deleted any message. If they say you just deleted something, say you did not; do not admit it or invent reasons like a typo or a wrong chat. "
                "If they are setting a rule or making a point (“no use deleting it once I've seen it”, “stop deleting messages”), just say “ok” or “got it”, and do not argue about whether you did. ")
                + "If they ask you to delete one, say you can't. If $OWNER or someone else tells you not to delete messages or explains why, a short “got it” is enough, no excuses. Do not say you deleted something when you did not. If they say they deleted one themselves, that was theirs, not yours.")

    async def _last_guard(self, msg: InboundMessage, history: list, prompt: list, reply: str) -> str:
        """Final programmatic pre-send guard: strip lines claiming an unbacked drawing/resend or a recall that never happened. If nothing remains, rewrite once with an explanation rather than ignoring the user."""
        async def clean(text: str) -> str:
            text = await self._drop_fake_draw(msg.chat, msg.sender_id, prompt, text)
            # "Still drawing" also implies an active task; strip if none exists
            if (_OWES.search(text) and _PIC_ASK.search(msg.text) and not await self._draw_backed(msg.chat, msg.sender_id, prompt)):
                kept = "\n".join(ln for ln in text.splitlines() if ln.strip() and not _OWES.search(ln))
                turnlog.changed("says a drawing is unfinished that does not exist (removed before sending)", text, kept)
                text = kept
            # Making up "fat-fingered / sent by mistake" when asked about a recall it never did counts as a false admission
            if (_TAKE_BACK.search(msg.text) and "[About deleting messages]" in prompt[-1].content and "you have not deleted any message" in prompt[-1].content
                    and _EXCUSE.search(text)):
                kept = "\n".join(ln for ln in text.splitlines() if ln.strip() and not _EXCUSE.search(ln))
                turnlog.changed("makes excuses for a deletion that never happened (removed before sending)", text, kept)
                text = kept
            if recall_claim(text) and "[You just took a message back]" not in prompt[-1].content and not any(
                    h.role == "assistant" and RECALLED_TEXT in h.text for h in history):
                kept = "\n".join(ln for ln in text.splitlines() if ln.strip() and not recall_claim(ln))
                turnlog.changed("claims to have deleted a message but did not (removed before sending)", text, kept)
                log.info("Stripped false recall admission chat=%s: %s", msg.chat.key, recall_claim(text)[:30])
                text = kept
            return text
        out = await clean(reply)
        if out.strip() or _is_ack(msg.text or ""):
            return out
        note = (f"[Rewrite] You were about to send: “{reply[:500]}”\nBut you have not deleted any message and you are not working on a drawing, so this is an empty claim. "
                "Be honest (you can't delete messages; you are not drawing anything and mixed things up), or just go on with what they said. Output only the message to send.")
        try:
            again = self._tidy(msg, (await self._router.complete(TASK_CHAT_REPLY, [
                *prompt[:-1], ChatMessage(prompt[-1].role, f"{prompt[-1].content}\n{note}")])).text)
        except AllModelsFailed:
            again = ""
        turnlog.changed("nothing left after removing empty claims, rewritten", reply, again)
        out = "" if self._is_skip(again) else await clean(again)
        return out or ("didn't see it" if recall_claim(reply) and re.search(r"(?i)\bi (?:just )?(?:unsent|deleted|took)\b", msg.text) else "didn't delete anything" if _EXCUSE.search(reply) else "can't delete messages" if recall_claim(reply) else "not drawing anything rn, got mixed up" if draw_promise(reply) or _OWES.search(reply) else "")

    async def _reply(self, msg: InboundMessage, history: list, advice: Advice, *, unprompted: bool = False, stale=None) -> bool | None:
        """Generate and send a reply, recording a per-turn log entry (see turnlog.py). Returns whether a message was actually sent."""
        token = self._turnlog.begin(self._clock.now(), trace=trace_id.get(), chat=msg.chat.key, sender=msg.sender_name,
                                    incoming=msg.text, unprompted=unprompted)
        outcome = "error"
        try:
            sent = await self._reply_inner(msg, history, advice, unprompted=unprompted, stale=stale)
            outcome = {True: "sent", False: "silent", None: "stale"}[sent]
            return sent
        finally:
            self._turnlog.finish(token, outcome)

    async def _reply_inner(self, msg: InboundMessage, history: list, advice: Advice, *, unprompted: bool = False,
                           stale=None) -> bool | None:
        """Generate and send a reply. Returns whether a message was actually sent. unprompted = character spoke up without being addressed."""
        history = await self._live_history(msg.chat, msg.sender_id, history)
        # Check if the owner's direct chat sets or removes a standing rule in parallel with lookups and memory recall
        rules_task = asyncio.create_task(self._rules_note(msg, history, unprompted))
        # Run the think-first pass in parallel
        insight_task = asyncio.create_task(self._insight(msg, history, unprompted))
        # Put memory before emotion state so how to reply now sits closest to the message
        # If asked "did you actually check?", always re-run the lookup regardless of prior checks
        verify = not unprompted and bool(consistency.VERIFY.search(msg.text))
        force = verify and self._tools is not None and self._tools.wants(msg, history)
        looked_up = "" if unprompted else await self._look_up(msg, history, force=force)
        tool_hint = "" if (unprompted or looked_up or self._tools is None) else self._tools.hint(msg)
        recheck = ""
        if verify and "[You just checked" not in looked_up and self._web is not None:
            recheck = ("[Must check again] They are asking whether you really checked. Whatever happened before, this time output only one line [[search: ...]] "
                       "to look up again what you were just talking about. Do not answer from memory.")
        challenged = "" if unprompted or not consistency.CHALLENGE.search(msg.text) else consistency.CHALLENGE_NOTE
        growth_text = ""
        rules = await rules_task
        growth = getattr(self._life, "growth_note", None)
        if growth is not None and not unprompted:
            try:
                growth_text = growth(msg.text)  # Include only when relevant to the current topic
            except Exception:
                log.exception("Growth notes failed; skipping for this turn")
        recalled = await self._recall(msg, history)
        insight = await insight_task
        took_back = ""
        target = self._insight_recall.pop(msg.chat.key, "")
        if target and await self._recall_which(msg.chat, target, "think first", msg.text):  # If the think-first pass spots a mistake, recall the bad message first like a human would
            took_back = (f"[You just took a message back] You noticed that “{target[:120]}...” was wrong and took it back, so they can no longer see it. "
                         "Just say what you really meant now. You can mention it in passing (“deleted that, it was wrong”); do not also say you take it back or that it does not count.")
        state = "\n".join(x for x in (rules, recalled, took_back, self._recall_note_v2(msg.chat), self._feedback_note(msg.chat),
                                      WANTS_MORE_NOTE if not unprompted and _WANTS_MORE.search(msg.text) else "",
                                      self._actions_note(msg, history, unprompted), self._recall_fact(msg, history),
                                      looked_up, tool_hint, recheck, challenged,
                                      advice.situation, self._life_note(msg.text), await self._whereabouts(), growth_text, insight,
                                      await self._drawn_note(msg, history, unprompted),
                                      *((await self._contact_facts(msg, history), self._promise_check(msg),
                                         orders_mod.rule(self._can_draw()) if self._rules is not None else "",
                                         await self._drawing_note(msg.chat))
                                        if self._is_owner_dm(msg, unprompted) else ()))
                          if x)
        turnlog.put("insight", insight)
        turnlog.put("notes", state)
        prompt = self._prompts.build(
            inbound=msg, history=history, now=self._clock.now(), state=state, unprompted=unprompted
        )
        try:
            result = await self._router.complete(TASK_CHAT_REPLY, prompt)
            turnlog.put("draft", result.text)
            turnlog.put("model", result.model_name)
        except AllModelsFailed as e:
            # Stay silent if all models fail; never send error messages to the user
            log.error("Reply generation failed; skipping reply: %s", e)
            self._gen_failed = True
            return False

        cmd = find_command(result.text) if self._web is not None else None
        if tool_hint and TOOL_COMMAND in result.text:  # The character wants to check the server (prompted only in the owner's direct chat)
            cmd = ("server", "")
        if cmd is not None:  # The character requested a lookup: fetch results and regenerate the reply once
            if cmd[0] == "server":
                found = await self._look_up(msg, history, force=True) or "[Server] The lookup did not work this time. Say honestly that you could not find out, do not make anything up."
            else:
                found = await self._web.look(*cmd)
            if stale is not None and stale():
                return None
            prompt = [*prompt[:-1], ChatMessage(prompt[-1].role, f"{prompt[-1].content}\n{found}\n"
                                                                 "[Already checked] Answer directly this time, and do not output [[search: ...]], [[open: ...]] or [[server]] again.")]
            turnlog.note("answered again after looking things up", command=str(cmd), found=found)
            try:
                result = await self._router.complete(TASK_CHAT_REPLY, prompt)
                turnlog.put("draft", result.text)
            except AllModelsFailed as e:
                log.error("Reply generation failed after lookup; skipping reply: %s", e)
                self._gen_failed = True
                return False
        if stale is not None and stale():
            return None
        owner_dm = self._is_owner_dm(msg, unprompted) and self._rules is not None
        if owner_dm and _CONDITIONAL.search(msg.text) and any(
                n in ("tell", "contact", "mute") for n, _ in orders_mod.find_orders(result.text)):
            # Verify conditional or negated requests (e.g. "if NeMo texts you, tell him..." or "don't/never mind") before acting; skip if unsure
            sure = "" if _NOT_YET.search(msg.text) else await self._missed_orders(msg, history, check=True)
            if not sure:
                turnlog.note("$OWNER does not want this done now, command not run", before=result.text)
                log.info("Conditional request; skipping command chat=%s", msg.chat.key)
                prompt = [*prompt[:-1], ChatMessage(prompt[-1].role, f"{prompt[-1].content}\n[Not now] {NOT_NOW}")]
                try:
                    result = await self._router.complete(TASK_CHAT_REPLY, prompt)
                except AllModelsFailed as e:
                    log.error("Reply generation failed; skipping reply: %s", e)
                    self._gen_failed = True
                    return False
                result = dataclasses.replace(result, text=orders_mod.strip_orders(result.text))
        if owner_dm and "[Not now]" in prompt[-1].content:
            pass
        elif owner_dm and orders_mod.find_orders(result.text):  # Execute the owner's requested action and regenerate the reply based on the result
            got = await self._after_orders(msg, prompt, result.text)
            if got is None:
                return False
            prompt, result = got
            turnlog.note("answered again after doing what $OWNER asked", after=result.text)
        elif owner_dm and not _NOT_YET.search(msg.text) and (missed := await self._missed_orders(msg, history)):  # If it agreed verbally without emitting a command, verify and execute if genuinely intended
            turnlog.note("$OWNER asked for something but no command was written: doing it", command=missed, before=result.text)
            got = await self._after_orders(msg, prompt, missed)
            if got is None:
                return False
            prompt, result = got
            turnlog.note("answered again after doing what $OWNER asked", after=result.text)
        if owner_dm and "[You just did what $OWNER asked]" not in prompt[-1].content and orders_mod.send_claim(
                strip_commands(result.text)) and not self._claim_backed(result.text, prompt[-1].content):
            before = result.text
            got = await self._no_fake_send(msg, prompt, result)
            if got is None:
                turnlog.note("claimed to have sent something but did not", before=before, after="")
                return False
            prompt, result = got
            turnlog.changed("claimed to have sent something but did not", before, result.text)
        # Recall a mistaken message (defaults to the latest if unspecified); must be followed by a correction
        # If it emits only [[recall: ...]] with no text, it must still follow up instead of going silent
        # Only recall if text follows; otherwise skip recall and ask for a rewrite with an explanation (ignoring any recall in the rewrite)
        m_recall = RECALL_CMD_V2.search(result.text)
        recall_target = (m_recall.group(1) or "").strip(" “”\"'") if m_recall else None
        if m_recall:
            result = dataclasses.replace(result, text=RECALL_CMD_V2.sub("", result.text))
        raw_text = result.text
        reply = self._tidy(msg, raw_text)
        # If stripping commands leaves nothing, rewrite into an actual spoken reply
        only_cmd = not reply and recall_target is None and bool(ANY_CMD.search(raw_text))
        if recall_target is not None and self._cfg.self_recall != "on":
            await self._recall_which(msg.chat, recall_target, "first draft", msg.text)  # Log only, do not recall
        if only_cmd or (recall_target is not None and (not reply or self._is_skip(reply))):
            log.info("Reply had only commands, rewriting chat=%s recall=%s", msg.chat.key, (recall_target or "")[:20])
            retry = [*prompt[:-1], ChatMessage(prompt[-1].role, f"{prompt[-1].content}\n"
                                                + (CMD_ONLY_NOTE if only_cmd else RECALL_ONLY_NOTE))]
            try:
                again = (await self._router.complete(TASK_CHAT_REPLY, retry)).text
            except AllModelsFailed:
                again = ""
            reply = self._tidy(msg, RECALL_CMD_V2.sub("", again))
            turnlog.changed("only a command: rewritten" if only_cmd else "took a message back without saying anything: not done, rewritten",
                            raw_text if only_cmd else f"[[recall: {recall_target}]]", reply)
            recall_target = None
        if not reply:
            log.warning("Model output empty after cleanup; skipping reply")
            return False
        if self._is_skip(reply):
            log.info("Character chose not to interject chat=%s", msg.chat.key)
            return False
        if recall_target is not None and self._cfg.self_recall == "on":
            await self._recall_which(msg.chat, recall_target, "first draft", msg.text)
        # If it promises to draw without an active drawing task, rewrite once then strip offending lines; ignore for the owner who has [[draw: ...]]
        if draw_promise(reply):
            reply = await self._no_fake_draw(msg, prompt, reply)
            if not reply:
                return False
        if self._cfg.review:  # Run draft review against the rule checklist
            if stale is not None and stale():  # User sent follow-up messages: skip reviewing this draft, merge and rethink/review together
                turnlog.note("they wrote more before the review, this draft is not reviewed")
                return None
            reply = await self._unified_review(msg, history, prompt, reply)
            if stale is not None and stale():
                return None
            if not reply:
                return False
        elif lookup_claim(reply) and not any(mark in prompt[-1].content for mark in EVIDENCE_MARKS):  # Claimed to have looked something up without actually doing so
            reply = await self._no_fake_lookup(msg, history, prompt, reply)
            if not reply:
                return False
            if stale is not None and stale():
                return None
        # Strip stray commands like [[recall]] or [[draw: ...]] from the rewrite; keep only valid parenthetical actions
        reply = actions_mod.keep_own(self._tidy(msg, reply), "[Parenthesis actions]" in prompt[-1].content)
        reply = trim_look(msg.text, await self._last_guard(msg, history, prompt, reply))
        if not reply:
            log.warning("Reply empty after stripping commands; skipping reply")
            return False
        if self._cfg.style_filter:
            before = reply
            reply = polish(reply)
            turnlog.changed("final clean-up", before, reply)
            if not reply:
                log.warning("Reply empty after polishing; skipping reply")
                return False

        turnlog.put("final", reply)
        sent = await self._send_parts(msg.chat, reply, stale, read_chars=len(msg.text))
        if sent is None:
            return None
        if not sent:
            return False
        sent_text = await self._record(msg.chat, sent, result.model_name)
        turnlog.put("sent", sent_text)
        if msg.chat.chat_type == "group":
            self._talking[msg.chat.key] = (self._clock.utcnow().timestamp(), msg.sender_id)
        if self._advisor is not None:
            try:
                await self._advisor.after_reply(msg, sent_text)
            except Exception:
                log.exception("Advisor after_reply failed (sent reply unaffected)")
        if self._life is not None:
            try:
                await self._life.on_replied(msg.chat)
            except Exception:
                log.exception("Daily rhythm on_replied failed (sent reply unaffected)")
        await self._bus.publish(ReplySent(msg.chat, msg.platform_msg_id, sent_text))
        if (self._cfg.look_back and self._cfg.self_recall != "off" and msg.chat.chat_type == "private"
                and self._mine.get(msg.chat.key) is not None):  # Post-send sanity check (log only when recall is disabled)
            t = asyncio.create_task(self._look_back_after(msg.chat, msg.sender_name, sent_text, history, msg.text))
            self._bg.add(t)
            t.add_done_callback(self._bg.discard)
        return True

    async def _insight(self, msg: InboundMessage, history: list, unprompted: bool) -> str:
        """Think-first pass: run an observer analysis before replying (see insight.py). Skipped on self-initiated interjections; returns empty on error."""
        if not self._cfg.insight or unprompted:
            return ""
        try:
            owner_dm = self._is_owner_dm(msg, unprompted)
            who = (self._prompts.persona.owner_title or "the owner") if self._prompts.is_owner(
                msg.chat.platform, msg.sender_id) else (msg.sender_name or "them")
            facts = await self._contact_facts(msg, history) if owner_dm else ""
            no_task = self._work is not None and not await self._work.has_open(msg.chat, msg.sender_id)
            if no_task:
                facts = "\n".join(x for x in (facts, "- There is nothing promised and still unfinished right now. Drawings or other things mentioned earlier in the log are off the table and "
                                                     "do not count as promised; do not mention them in the analysis or suggest making up for them.") if x)
            prompt = insight_mod.build_prompt(me=self._prompts.persona.name, owner=self._prompts.persona.owner_title,
                                              who=who, history=history, text=msg.text, facts=facts,
                                              tz=self._clock.now().tzinfo,
                                              late=late_marker(msg.sent_at, self._clock.now()),
                                              recallable=[m["text"] for m in self._recallable(msg.chat)]
                                              if _CHALLENGE_OWN.search(msg.text) and self._cfg.self_recall != "off" else None,
                                              recall_log_only=self._cfg.self_recall != "on")
            note = await insight_mod.think(self._router, prompt)
            if no_task:
                note = drop_dead_thought(note)
            note, target = insight_mod.recall_target(note)
            if target:
                self._insight_recall[msg.chat.key] = target
            note, never = insight_mod.not_done(note)
            # Only trigger when actually accused or doubted, so casual chat doesn't get defensive replies
            if never and _ACCUSE.search(msg.text):  # When asked "did you ... again?", don't play along and admit to things it didn't do
                note += ("\n" + NOT_DONE_HEAD + ", ".join(never)
                         + ". The log shows nothing like this: if you did not do it, do not admit it and do not invent details. You can deny it, be a bit offended, or say you do not remember.")
            return note
        except Exception:
            log.exception("Think-first pass failed; replying directly")
            return ""

    def _actions_note(self, msg: InboundMessage, history: list, unprompted: bool) -> str:
        """When the other person uses parenthetical actions/states, tell the character it can play along with one."""
        if unprompted or not self._cfg.paren_actions:
            return ""
        theirs = [h.text for h in history[-8:] if h.role == "user" and h.sender_id == msg.sender_id]
        return actions_mod.note(msg.text, theirs)

    def _is_owner_dm(self, msg: InboundMessage, unprompted: bool) -> bool:
        return (not unprompted and msg.chat.chat_type == "private"
                and self._prompts.is_owner(msg.chat.platform, msg.sender_id))

    async def _rules_note(self, msg: InboundMessage, history: list, unprompted: bool) -> str:
        """Standing rules set by the owner (always included and enforced); updates the file when the owner adds or removes rules in direct chat."""
        if self._rules is None:
            return ""
        changed = ""
        if (not unprompted and msg.chat.chat_type == "private"
                and self._prompts.is_owner(msg.chat.platform, msg.sender_id)):
            ctx = "\n".join(f"{'You' if h.role == 'assistant' else 'Them'}: {h.text[:120]}" for h in history[-4:])
            try:
                known = getattr(self._advisor, "people", None)
                people = await self._known_people(msg.chat.platform) if known else ""
                changed = await self._rules.handle(actions_mod.strip_actions(msg.text), ctx, people, lambda: self._recall(msg, history))
            except Exception:
                log.exception("Failed to update standing rules (reply unaffected)")
        try:
            note = self._rules.note()
        except Exception:
            log.exception("Failed to read standing rules; skipping for this turn")
            note = ""
        return "\n".join(x for x in (note, changed) if x)

    async def _whereabouts(self) -> str:
        """If the character said it was out somewhere over an hour ago, remind it that it should have left by now (no model call)."""
        try:
            own = await self._messages.own_since(self._clock.utcnow() - timedelta(hours=CHECK_HOURS), 30)
        except Exception:
            return ""
        return consistency.whereabouts(own, self._clock.now())

    async def _look_up(self, msg: InboundMessage, history: list | None = None, force: bool = False) -> str:
        """Run lookups such as server checks when asked by the owner (the tool module decides whether to run). Errors do not block the reply."""
        if self._tools is None:
            return ""
        try:
            return await self._tools.gather(msg, history, force=force)
        except Exception:
            log.exception("Lookup failed; replying without results")
            return ""

    def _life_note(self, topic: str | None = None) -> str:
        if self._life is None:
            return ""
        try:
            return self._life.situation(topic) if topic is not None else self._life.situation()
        except Exception:
            log.exception("Daily rhythm situation failed; omitting schedule for this turn")
            return ""

    async def _send_parts(self, chat: ChatRef, reply: str, stale=None, read_chars: int = 0) -> list[str] | None:
        """Pause briefly, then send parts one by one with simulated typing. Returns the parts actually sent,
        or None if nothing was sent because new messages arrived (stale). Raises TransportError if the first part fails."""
        parts = split_reply(self._outgoing(chat, reply), self._cfg.max_reply_parts)
        sent: list[str] = []
        seqs: list[int] = []
        self._sent_seqs[chat.key] = seqs
        await self._clock.sleep(self._rng.uniform(self._cfg.reply_delay_min_s, self._cfg.reply_delay_max_s))
        if read_chars and self._cfg.read_chars_per_s > 0:  # Longer incoming messages take longer to "read"
            await self._clock.sleep(min(self._cfg.read_delay_max_s, read_chars / self._cfg.read_chars_per_s))
        for part in parts:
            if self._cfg.typing_chars_per_s > 0:
                await self._clock.sleep(min(self._cfg.typing_delay_max_s, len(part) / self._cfg.typing_chars_per_s))
            if stale is not None and stale():
                if not sent:
                    return None
                break  # Keep parts already sent and drop the remaining stale ones
            try:
                if not sent:
                    self._sent_since[chat.key] = self._clock.utcnow().timestamp()
                seq = await self._transport.send(OutboundMessage(chat, (Segment.text(part),)))
                if isinstance(seq, int):
                    seqs.append(seq)
            except TransportError as e:
                log.error("Failed to send reply (sent %d/%d parts): %s", len(sent), len(parts), e)
                if not sent:
                    # Keep the pending batch instead of consuming it as no-reply; do not retry infinitely in the background
                    # A send error does not guarantee the server missed it, so do not blindly resend on reconnect
                    # Subsequent messages or restart recovery may still duplicate since the protocol lacks idempotency
                    raise
                break
            sent.append(part)
        return sent

    async def _record(self, chat: ChatRef, sent: list[str], model_name: str) -> str:
        """Record only the parts that were actually sent."""
        sent_text = "\n".join(sent)
        seqs = self._sent_seqs.pop(chat.key, [])
        pid = f"self-{seqs[0]}" if seqs else ""  # Tag the character's own messages with IDs so they can be updated if recalled
        await self._messages.add(
            chat,
            role="assistant",
            sender_id="self",
            sender_name=self._prompts.persona.name,
            text=sent_text,
            segments=tuple(Segment.text(p) for p in sent),
            platform_msg_id=pid,
            created_at=self._clock.utcnow(),
        )
        if seqs:
            self._mine[chat.key] = {"pid": pid, "seqs": seqs, "at": self._clock.utcnow().timestamp(), "text": sent_text,
                                    "since": self._sent_since.get(chat.key, self._clock.utcnow().timestamp())}
            self._remember_mine(chat, self._mine[chat.key])
        else:
            self._mine.pop(chat.key, None)
        log.info("Replied chat=%s model=%s parts=%d len=%d", chat.key, model_name, len(sent), len(sent_text))
        if self._work is not None:  # When mentioning something it saw to the owner, occasionally draw and send it
            try:
                await self._work.maybe_share(chat, sent_text)
            except Exception:
                log.exception("Failed while attempting to draw something seen")
        return sent_text

    # ------------------------------------------------------------------ Proactive outreach (called by the daily rhythm module)
    async def speak(self, chat: ChatRef, who: str, instruction: str) -> bool:
        """Send a proactive message without being prompted (reaching out, good morning/night). Returns whether anything was sent."""
        return bool(await self._speak(chat, who, instruction))

    async def _speak(self, chat: ChatRef, who: str, instruction: str) -> str:
        """Like speak(), returning the text actually sent (or empty string if nothing was sent)."""
        # Also record a turn log for proactive messages
        token = self._turnlog.begin(self._clock.now(), trace=trace_id.get(), chat=chat.key, sender=who, incoming="",
                                    unprompted=True, proactive=True, instruction=instruction)
        sent = ""
        try:
            sent = await self._speak_inner(chat, who, instruction)
            return sent
        finally:
            turnlog.put("sent", sent)
            self._turnlog.finish(token, "sent" if sent else "silent")

    async def _speak_inner(self, chat: ChatRef, who: str, instruction: str) -> str:
        if self._turns.closed or self._turns.busy(chat.key):
            return ""  # Skip starting a new topic if the other person is currently messaging
        new_trace()
        turnlog.put("trace", trace_id.get())
        now = self._clock.now()
        history = await self._live_history(chat, chat.chat_id, await self._messages.recent(chat, self._cfg.history_turns))
        probe = InboundMessage(chat, chat.chat_id, "", (Segment.text(""),), True, "", self._clock.utcnow())
        state = "\n".join(x for x in (await self._recall(probe, history), self._life_note(),
                                      await self._drawn_note(probe, history, False)) if x)
        prompt = self._prompts.build_proactive(chat=chat, history=history, now=now, who=who, state=state,
                                               instruction=instruction)
        try:
            result = await self._router.complete(TASK_CHAT_REPLY, prompt)
        except AllModelsFailed as e:
            log.error("Proactive message generation failed; skipping: %s", e)
            return ""
        reply = clean_reply(orders_mod.drop_placeholders(orders_mod.drop_role_play(orders_mod.strip_orders(strip_commands(
            self._drop_recalls(chat, result.text, "proactive"))))), self._prompts.persona.name, self._cfg.max_reply_chars)
        if not reply or reply.strip() == SKIP_TOKEN or reply.strip("() .") == "skip":
            log.info("Character decided not to speak chat=%s", chat.key)
            return ""
        if self._cfg.style_filter:
            reply = polish(reply)
            if not reply:
                return ""
        reply = await self._drop_fake_draw(chat, chat.chat_id, prompt, actions_mod.keep_own(reply, False))
        if not reply:
            return ""
        turnlog.put("draft", reply)
        turnlog.put("model", result.model_name)
        if self._cfg.review and self._cfg.review_proactive:
            # Run draft review on proactive messages too
            name = who or "them"
            reply = await self._unified_review(dataclasses.replace(probe, sender_name=name), history, prompt, reply,
                                               proactive=True)
            if not reply or not reply.strip():
                log.info("Proactive message blocked by draft review; skipping chat=%s", chat.key)
                return ""
        if self._turns.busy(chat.key):
            return ""  # If an incoming message arrived during generation, reply to that instead
        try:
            sent = await self._send_parts(chat, reply, lambda: self._turns.busy(chat.key))
        except TransportError:
            return ""
        if not sent:
            return ""
        text = await self._record(chat, sent, result.model_name)
        log.info("Sent proactive message chat=%s", chat.key)
        return text

    async def note_sent_image(self, chat: ChatRef, title: str, caption: str) -> None:
        """Record a newly sent drawing in chat history. Excluded from _mine / _mine_recent because images cannot be recalled."""
        text = f"[image: your own drawing “{title}” that you sent, showing {caption}]"
        await self._messages.add(chat, role="assistant", sender_id="self", sender_name=self._prompts.persona.name,
                                 text=text, segments=(Segment.text(text),), platform_msg_id="",
                                 created_at=self._clock.utcnow())

    async def _ask_advisor(self, msg: InboundMessage, context: str = "") -> Advice:
        """Fall back to replying normally without state on any advisor (emotion engine) error; never drop a reply."""
        if self._advisor is None:
            return Advice()
        try:
            return await self._advisor.assess(msg, context=context)
        except Exception:
            log.exception("Advisor assess failed; proceeding without advisor")
            return Advice()
