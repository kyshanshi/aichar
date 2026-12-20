"""If the text of a quoted message cannot be fetched in a direct chat, the prompt lists the character's latest messages as a clue."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from aichar.character import PromptBuilder
from aichar.core.events import Segment
from aichar.storage.repos import StoredMessage

from .conftest import private_msg
from .test_humanlike import PERSONA

T0 = datetime(2026, 12, 10, 13, 20, tzinfo=timezone.utc)


def _quoted(text="?"):
    msg = private_msg(text)
    return replace(msg, segments=(Segment("reply", {"message_id": "77"}), Segment.text(text)))


def _history():
    return [StoredMessage("assistant", "self", "Finn", "I'm drawing the windowsill in my sketchbook", T0, 1),
            StoredMessage("user", "1001", "Robin", "so tired", T0 + timedelta(minutes=1), 2)]


def test_private_missing_quote_lists_own_recent():
    msg = _quoted()
    assert "[quoted a message]" in msg.text
    out = PromptBuilder(PERSONA).build(inbound=msg, history=_history(), now=T0 + timedelta(minutes=2))
    assert "[Quoted text missing]" in out[-1].content and "drawing the windowsill" in out[-1].content


def test_switch_off_and_normal_quote_unchanged():
    off = PromptBuilder(PERSONA, quote_fallback=False).build(inbound=_quoted(), history=_history(), now=T0)
    assert "[Quoted text missing]" not in off[-1].content
    plain = PromptBuilder(PERSONA).build(inbound=private_msg("so tired"), history=_history(), now=T0)
    assert "[Quoted text missing]" not in plain[-1].content
