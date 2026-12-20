"""Shared imports, constants, and helpers for the reply pipeline."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from datetime import datetime, timedelta
import random
import re

from aichar.character import SKIP_TOKEN, PromptBuilder, clean_reply, split_reply
from aichar.character.prompt import late_marker
from aichar.conversation.advisor import TOOL_COMMAND, Advice, LifePort, MemoryPort, ReplyAdvisor, ToolPort, WebPort
from aichar.web.service import find_command, strip_commands
from aichar.core.clock import Clock
from aichar.core.config import ConversationConfig
from aichar.core.events import (ChatRef, InboundMessage, MessageRecalled, OutboundMessage, ReplySent, Segment,
                                segments_to_text)
from aichar.event_bus import EventBus
from aichar.llm_router import AllModelsFailed, ChatMessage, LLMRouter
from aichar.observability import new_trace, trace_id
from aichar.storage.repos import MessageRepo, StateRepo
from . import actions as actions_mod
from . import consistency
from . import insight as insight_mod
from . import orders as orders_mod
from . import review as review_mod
from . import turnlog
from .style import EVIDENCE_MARKS, fake_lookup_note, format_problems, lookup_claim, polish

CHECK_HOURS = 6  # Consistency check window in hours for comparing against the character's own recent messages
VISION_MAX = 3  # Max images to describe per turn
FILES_MAX = 3  # Max incoming files to read per turn
LINKS_MAX = 2  # Max incoming links to open automatically per turn
BACKFILL_HOURS = 14  # Max lookback hours for startup offline backfill (matches the missed-message catch-up window)
RECALLED_TEXT = "[message deleted]"
# Only allow the think-first pass to consider recalling when the user questions or points out a flaw in a recent message
# Without this gate, casual teasing triggers too many false recalls in the think-first pass
_CHALLENGE_OWN = re.compile(r"(?i)\[quoting you|\bwhat do you mean\b|\bwhat does that mean\b|\bwhat is that supposed to mean\b|\bi thought you said\b|\byou (?:just )?said\b"
                            r"|\bdidn'?t you (?:just )?say\b|\bwrong (?:chat|person)\b|\bwhich (?:one )?is it\b|\bmake up your mind\b|\bthat contradicts\b|\bso (?:is it|are you|do you|did you)\b[^\n]{0,40}\bor\b|\bhuh\?|\bwait what\b")
RECALL_CMD_V2 =re.compile(r"(?i)^\s*\[\[\s*recall\s*(?::\s*([^\]]*))?\]\]\s*")  # Optional target prefix form: [[recall: opening words]]
RECALL_WINDOW_S = 110
# Any [[recall...]] marker anywhere (including rewritten drafts) and all internal model-to-code commands must never be sent verbatim
RECALL_ANY = re.compile(r"(?i)\[\[\s*recall\s*(?::\s*([^\]]*))?(?:\]\]|$)")
ANY_CMD = re.compile(r"(?i)\[\[\s*(?:recall|tell|contact|mute|unmute|tasks|draw|search|open|server|redo|send|not done)\s*(?::[^\]]*)?\]\]")
_REWRITE_CLAIM = re.compile(r"(?i)\b(?:looked (?:it |that )?up|googled|searched|just checked|(?:it )?says online|(?:the )?(?:internet|forecast|site) says|according to)\b")  # Detects unverified claims of having checked something introduced by a draft review rewrite
# Time window and max count for informing the next turn about drafts blocked by draft review in the same chat
FEEDBACK_WINDOW_S = 30 * 60
FEEDBACK_KEEP = 3
# User explicitly asks to hear more
_WANTS_MORE = re.compile(r"(?i)\bso (?:short|brief)\b|\btoo short\b|\bthat'?s (?:it|all)\?|\bis that (?:it|all)\b|\b(?:say|tell me|talk) (?:a (?:bit|little) )?more\b|\bmore detail\b|\bin detail\b|\belaborate\b|\bgo on\b"
                         r"|\bintroduce yourself\b|\b(?:tell me|talk) about (?:yourself|you)\b|\bdry (?:text|repl)")
WANTS_MORE_NOTE = ("[They want more] They want to know more about you, or feel your last reply was too short. Say a bit more this time: pick one or "
                   "two concrete things the way friends do (what you are working on, something small, what you think). Do not recite your description "
                   "(looks, personality, who you know), do not repeat what you just said in other words, and do not explain that you are a person of few words.")
NOT_DONE_HEAD = "[Not done] "
# User is accusing or suspecting the character of doing something (only then does "do not admit what was not done" apply)
_ACCUSE = re.compile(r"(?i)\bdid you\b|\bwas (?:it|that) you\b|\bhave you been\b|\byou (?:did|took|ate|broke|stole|lost|deleted|touched|moved|hid|forgot|promised|said)\b|\byour fault\b|\bwhy did you\b|\byou'?ve been\b|\bagain, (?:didn'?t|haven'?t) you\b")
# User is asking about something said earlier, so repeating prior info is valid and should not be stripped
_RECALL_ASK = re.compile(r"(?i)\bwhat (?:was|were|did) (?:that|it|you (?:say|mean)|the)\b|\byou (?:just )?said\b|\bsay (?:that|it) again\b|\bremind me\b|\bwhat (?:time|day|number) was\b"
                         r"|\bare you sure\b|\byou sure\b|\breally\?|\bfor real\b|\bright\?|\bis that (?:right|true)\b"  # repeating it is also right when doubted
                         r"|\bwhy (?:did|would|do) you say\b|\bdo you remember\b|\bremember (?:when|what|that)\b")  # Follow-up pressing on what the character said
# User is asking a question: better to restate the answer than stay silent
_QUESTION = re.compile(r"(?i)\?|^\s*(?:why|how|what|where|who|when|which|whose)\b|\b(?:do|did|does|are|is|can|could|would|will|have|should) (?:you|i|we|he|she|it|they)\b[^.!\n]*$")


def _asked(text: str) -> bool:
    """Return whether the user is asking, questioning, or pressing the character this turn, in which case edits must not reduce the reply to silence.
    Includes skeptical phrases without a question mark (like "really" or "no way") so draft review does not strip a restated answer."""
    return bool(_QUESTION.search(text) or consistency.CHALLENGE.search(text) or _RECALL_ASK.search(text))


_URL = re.compile(r"https?://[^\s\]\)<>\"]+")
# User only gave a brief acknowledgement (e.g. closing a topic or after the character said it is going to do something): no reply needed
_ACK = re.compile(r"(?:ok(?:ay)?|k+|kk|okie|alright|all right|got it|gotcha|sure|sure thing|yep|yup|yeah|yes|yea|ya|cool|nice|great|perfect|fine|fair|fair enough|noted|"
                  r"sounds good|will do|makes sense|i see|oh|ah|mhm+|mm+|hm+|np|no problem|thanks|thank you|thx|ty|bye|see ya|later|go ahead|have fun|👌|👍)")


# Repeated acknowledgements like "ok ok" or "yeah sure" also count
_ACK_REPEAT = re.compile(rf"(?:{_ACK.pattern}[\s,.!]*){{1,3}}")


def _is_ack(text: str) -> bool:
    """Return whether the entire message (including merged lines) consists solely of brief acknowledgements."""
    lines = [ln.strip(" .!~,").lower() for ln in text.splitlines() if ln.strip()]
    return bool(lines) and all(_ACK_REPEAT.fullmatch(ln) for ln in lines)
MANY_NOTE = ("[They sent {n} messages in a row] Read them all first and work out what the whole turn is about, then reply once. "
             "You do not need to answer each one; respond to what matters most. Answering several things separately is fine too, but decide that first.")
CATCHUP_MAX_AGE_S = 14 * 3600  # Max age for unanswered messages to still be considered for catch-up
CATCHUP_MIN_AGE_S = 120  # Minimum idle time before an unanswered message counts as missed (normal pipeline may still be processing)
CATCHUP_NOTE = ("[Reply timing] They sent this {when}. You did not answer back then (you had not seen it or were busy) and only see it now. "
                "First decide whether to reply at all: if it was too long ago, only a passing remark, already over, or needs no answer, do not reply and output only "
                + SKIP_TOKEN + ". If a reply makes sense, pick it up naturally, at most mention that you only just saw it, with no explaining and no apology. "
                               "You do not need to answer each message, but do respond to the main thing they said (good news, how they are, a question), not a side detail or an old topic.")
from .turns import Entry, TurnBuffer

_GO_FIND = re.compile(r"(?i)\bgo\b|\btalk to\b|\bcheer\b|\bcontact\b|\bask\b|\bcheck on\b|\bmessage\b|\bkeep (?:her|him|them) company\b")
from aichar.transport.base import Transport, TransportError

log = logging.getLogger(__name__)

TASK_CHAT_REPLY = "chat_reply"


_IMAGE_TYPES = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif", "webp": "image/webp",
                "bmp": "image/bmp"}
_AUDIO = {"mp3", "flac", "wav", "m4a", "aac", "ogg", "amr", "silk", "wma"}
_VIDEO = {"mp4", "mov", "mkv", "avi", "flv", "wmv", "webm", "m4v"}


def _file_kind(name: str) -> str:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    return "image" if ext in _IMAGE_TYPES else "audio" if ext in _AUDIO else "video" if ext in _VIDEO else "doc"


__all__ = ['actions_mod', 'RECALL_ANY', 'ANY_CMD', '_CHALLENGE_OWN', 'RECALL_CMD_V2', 'late_marker', 'asyncio', 'dataclasses', 'logging', 'datetime', 'timedelta', 'random', 're', 'SKIP_TOKEN', 'PromptBuilder', 'clean_reply', 'split_reply', 'TOOL_COMMAND', 'Advice', 'LifePort', 'MemoryPort', 'ReplyAdvisor', 'ToolPort', 'WebPort', 'find_command', 'strip_commands', 'Clock', 'ConversationConfig', 'ChatRef', 'InboundMessage', 'MessageRecalled', 'OutboundMessage', 'ReplySent', 'Segment', 'segments_to_text', 'EventBus', 'AllModelsFailed', 'ChatMessage', 'LLMRouter', 'new_trace', 'trace_id', 'MessageRepo', 'StateRepo', 'consistency', 'insight_mod', 'orders_mod', 'review_mod', 'turnlog', 'EVIDENCE_MARKS', 'fake_lookup_note', 'format_problems', 'lookup_claim', 'polish', 'CHECK_HOURS', 'VISION_MAX', 'FILES_MAX', 'LINKS_MAX', 'BACKFILL_HOURS', 'RECALLED_TEXT', 'RECALL_WINDOW_S', '_REWRITE_CLAIM', 'FEEDBACK_WINDOW_S', 'FEEDBACK_KEEP', '_WANTS_MORE', 'WANTS_MORE_NOTE', 'NOT_DONE_HEAD', '_ACCUSE', '_RECALL_ASK', '_QUESTION', '_asked', '_URL', '_ACK', '_ACK_REPEAT', '_is_ack', 'MANY_NOTE', 'CATCHUP_MAX_AGE_S', 'CATCHUP_MIN_AGE_S', 'CATCHUP_NOTE', 'Entry', 'TurnBuffer', '_GO_FIND', 'Transport', 'TransportError', 'log', 'TASK_CHAT_REPLY', '_IMAGE_TYPES', '_AUDIO', '_VIDEO', '_file_kind']
