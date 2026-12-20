"""Recent contact facts (anonymous mode, memory.owner_sees_others: false): no waiting for long-term memory, no private chat content leaking, exact about time and platform.
The default mode (the owner may know who wrote and about what) is tested in test_life_memory.py."""
import dataclasses
from datetime import datetime, timedelta, timezone

from aichar.core.events import ChatRef
from aichar.storage import MemoryRepo, MessageRepo, StateRepo

from .conftest import TZ, FakeProvider, group_msg, ok, private_msg
from .test_memory import OWNER, T0, add_memory, owner, store
from .test_memory import make_memory as _make_memory


def make_memory(db, clock, provider, **cfg):
    return _make_memory(db, clock, provider, owner_sees_others=False, **cfg)


async def test_one_private_message_is_known_before_consolidation(db, clock):
    provider = FakeProvider([ok("should not be called")])
    mem = make_memory(db, clock, provider)
    other = dataclasses.replace(private_msg("this is a secret that must not leak", sender="2002", at=T0 - timedelta(minutes=5)),
                                sender_name="a nickname that must not leak")
    await store(db, other)

    text = await mem.recall(owner("did anyone write to you"), [])

    assert "[Recent contacts]" in text
    assert "1 person sent 1 direct message" in text and "the last one at 11-15 20:55" in text
    assert "today" in text and "the last 24 hours" in text
    assert "a secret" not in text and "a nickname that must not leak" not in text and "2002" not in text
    assert "do not say whether you answered" in text
    assert await MemoryRepo(db).list_all() == [] and provider.calls == []


async def test_contacts_are_available_without_retrieved_long_term_memories(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await store(db, private_msg("hello", sender="2002", at=T0))
    # Even when the question matches no rule, real recent messages are given as facts in the owner's context.
    text = await mem.recall(owner("how was your day"), [])
    assert "1 person sent" in text and "[You remember]" not in text


async def test_contacts_do_not_replace_long_term_memories(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await store(db, private_msg("hello", sender="2002"))
    await add_memory(db, owner("x").chat, "Cap is moving to Porto next week")
    text = await mem.recall(owner("moving to Porto, and did anyone write to you today"), [])
    assert text.startswith("[You remember]") and "moving to Porto" in text
    assert "[Recent contacts]" in text and "1 person sent" in text


async def test_only_owner_in_private_gets_other_contact_facts(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await store(db, private_msg("said in private", sender="2002"))
    assert await mem.recall(private_msg("did anyone write to you", sender="3003"), []) == ""
    assert await mem.recall(dataclasses.replace(group_msg("did anyone write to you", mentioned=True), sender_id=OWNER), []) == ""
    impostor = dataclasses.replace(private_msg("did anyone write to you", sender=OWNER), chat=ChatRef("other", "private", OWNER))
    assert await mem.recall(impostor, []) == ""


async def test_contact_aggregation_counts_people_not_bubbles_and_excludes_other_sources(db, clock):
    repo = MessageRepo(db)
    await store(db, private_msg("first from A", sender="2002", msg_id="1"))
    await store(db, private_msg("second from A", sender="2002", msg_id="2"))
    await store(db, private_msg("hello from B", sender="3003", msg_id="1"))
    await store(db, owner("the owner does not count as someone else"))
    await store(db, private_msg("an answer is not an incoming message", sender="4004"), role="assistant")
    await store(db, group_msg("ordinary group talk is not writing to the character", mentioned=False))
    other_platform = dataclasses.replace(private_msg("another platform", sender="5005"), chat=ChatRef("other", "private", "5005"))
    await store(db, other_platform)
    await store(db, private_msg("from the future, not counted", sender="6006", at=T0 + timedelta(seconds=1)))
    await store(db, private_msg("outside the window, not counted", sender="7007", at=T0 - timedelta(days=1, seconds=1)))

    result = await repo.recent_private_contacts("fake", OWNER, T0 - timedelta(days=1), T0)
    assert result.people == 2 and result.messages == 3
    assert result.latest_at == T0


async def test_contact_time_window_includes_boundaries_and_is_timezone_aware(db, clock):
    start = T0 - timedelta(days=1)
    await store(db, private_msg("lower bound", sender="2002", at=start.astimezone(timezone.utc)))
    await store(db, private_msg("upper bound", sender="3003", at=T0.astimezone(timezone.utc)))
    await store(db, private_msg("before the lower bound", sender="4004", at=start - timedelta(microseconds=1)))
    result = await MessageRepo(db).recent_private_contacts("fake", OWNER, start, T0)
    assert result.people == 2 and result.messages == 2 and result.latest_at == T0


async def test_today_and_last_24_hours_are_not_confused(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    yesterday = datetime(2026, 11, 14, 23, 30, tzinfo=TZ)
    await store(db, private_msg("a message from last night", sender="2002", at=yesterday))
    text = await mem.recall(owner("did anyone write to you today"), [])
    today_line = next(line for line in text.splitlines() if line.startswith("- today"))
    last_day_line = next(line for line in text.splitlines() if line.startswith("- the last 24 hours"))
    assert "no direct messages from anyone else" in today_line and "11-15 00:00" in today_line
    assert "1 person sent" in last_day_line and "11-14 23:30" in last_day_line


async def test_yesterday_question_uses_the_local_calendar_day(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await store(db, private_msg("early yesterday", sender="2002", at=datetime(2026, 11, 14, 6, 0, tzinfo=TZ)))
    await store(db, private_msg("midnight today", sender="3003", at=datetime(2026, 11, 15, 0, 0, tzinfo=TZ)))
    text = await mem.recall(owner("did anyone write to you yesterday"), [])
    assert "yesterday (11-14 00:00 to 11-14 23:59)" in text
    assert "1 person sent 1 direct message" in text and "the last one at 11-14 06:00" in text
    assert "the last 24 hours" not in text and "midnight today" not in text


async def test_no_contacts_is_qualified_not_absolute_denial(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    text = await mem.recall(owner("has anyone messaged you"), [])
    assert "no direct messages from anyone else in the saved log" in text
    assert "finding nothing must not be told as nobody ever wrote" in text
    assert "mentions in groups, unsaved messages and other periods are not counted here" in text
    assert await mem.recall(owner("what's for dinner"), []) == ""


async def test_private_memory_content_stays_private_even_when_contact_exists(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]), share_across_chats=False)  # old rule (privacy boundary)
    other = private_msg("the top secret words", sender="2002")
    await store(db, other)
    await add_memory(db, other.chat, "Robin mentioned a top secret plan in private", subject="2002", importance=0.9, kind="fact")
    text = await mem.recall(owner("Robin's top secret plan, and did anyone write to you"), [])
    assert "1 person sent" in text and "Robin" not in text and "top secret" not in text


async def test_recent_before_uses_write_order_and_excludes_current_batch(db, clock):
    repo = MessageRepo(db)
    chat = owner("x").chat
    ids = []
    for n in range(4):
        # The times are reversed on purpose: reading the history must not depend on clock differences between the platform and this machine.
        msg = owner(f"line {n}", n, at=T0 - timedelta(minutes=n))
        ids.append(await repo.add(msg.chat, role="user", sender_id=msg.sender_id, sender_name=msg.sender_name,
                                  text=msg.text, segments=msg.segments, platform_msg_id=msg.platform_msg_id,
                                  created_at=msg.sent_at))
    await store(db, private_msg("another chat", sender="2002"))
    history = await repo.recent_before(chat, ids[3], 2)
    assert [m.text for m in history] == ["line 1", "line 2"]
    assert [m.id for m in history] == ids[1:3]
    assert await repo.recent_before(chat, ids[0], 10) == []
    assert await repo.recent_before(chat, ids[3], 0) == []


async def test_state_list_prefix_uses_literal_prefix(db, clock):
    repo = StateRepo(db)
    for key, value in [("pending:a", {"ids": [1, 2]}), ("pending:b", None), ("other:a", 3),
                       ("under_score:a", [4]), ("underXscore:a", [5]), ("percent%:a", True)]:
        await repo.set(key, value, T0)
    assert await repo.list_prefix("pending:") == {"pending:a": {"ids": [1, 2]}, "pending:b": None}
    assert await repo.list_prefix("under_score:") == {"under_score:a": [4]}
    assert await repo.list_prefix("percent%:") == {"percent%:a": True}
