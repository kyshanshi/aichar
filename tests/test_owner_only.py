"""Saying plainly that it does not know; only the owner hears about the server; IPs and ports are matched to people."""
import dataclasses
import json
from datetime import timedelta

import httpx

from aichar.character import PromptBuilder
from aichar.core.events import ChatRef
from aichar.storage import MemoryRepo, StateRepo
from aichar.tools.service import ToolService

from .conftest import FakeProvider, make_router, ok, private_msg
from .test_memory import OWNER, PERSONA, T0, make_memory, owner, store
from .test_tools import McpClient, McpServerConfig, ToolsConfig, pick

OWNER_CHAT = owner("x").chat


async def add(db, text, *, kind="fact", scope=OWNER_CHAT.key, importance=0.6, at=T0):
    return await MemoryRepo(db).add(kind=kind, text=text, importance=importance, scope=scope, subject_id=OWNER,
                                    subject_name="Cap", source_from_id=1, source_to_id=1, created_at=at)


def test_say_you_dont_know_instead_of_cant_tell():
    text = PromptBuilder(PERSONA).system_prompt()
    assert "Do not say you “can't tell” them" in text


async def test_server_things_from_owner_chat_stay_with_owner(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await add(db, "3 IPs are connected to port 20443 on Cap's server right now")
    await add(db, "Cap plays Catan and won a cup once")
    assert "port 20443" in await mem.recall(owner("who is connected to the server right now"), [])
    other = await mem.recall(private_msg("who is connected to Cap's server right now", sender="3003"), [])
    assert "20443" not in other
    assert "Catan" in await mem.recall(private_msg("does Cap play Catan", sender="3003"), [])  # anything that is not about the server works as usual


async def test_digests_and_day_summaries_lose_the_server_sentences_for_others(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await MemoryRepo(db).add(kind="episode", text="Cap asked about Catan, Finn said they never played it. Finn checked the server for Cap, 3 IPs were online on 20443.",
                             importance=0.5, scope=OWNER_CHAT.key, subject_id=OWNER, subject_name="Cap",
                             source_from_id=1, source_to_id=1, created_at=T0 - timedelta(days=1), keywords="Catan board game server")
    text = await mem.recall(private_msg("have you ever played that board game Catan", sender="3003"), [])
    assert "Cap asked about Catan, Finn said they never played it." in text and "20443" not in text and "server" not in text
    await MemoryRepo(db).put_single(kind="day", scope="day:2026-11-14", text="Finn took the books back to the library. Checked the server load for Cap.",
                                    subject_id="self", subject_name="Finn", created_at=T0 - timedelta(days=1))
    day = await mem.recall(private_msg("what did you do yesterday", sender="3003"), [])
    assert "library" in day and "server" not in day
    assert "server" in await mem.recall(owner("what did you do yesterday"), [])


async def test_others_asking_who_came_do_not_see_owner_server_lines(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    t = T0 - timedelta(minutes=30)
    await store(db, dataclasses.replace(owner("who is connected to port 20443", 1, at=t), sender_name="NightFerry"))
    await store(db, dataclasses.replace(owner("what's for dinner", 2, at=t), sender_name="NightFerry"))
    text = await mem.recall(private_msg("did anyone write to you just now", sender="3003"), [])
    assert "- Cap (" in text and "what's for dinner" in text and "20443" not in text


async def test_owner_notes_find_who_uses_an_ip_or_port(db, clock):
    mem = make_memory(db, clock, FakeProvider([ok()]))
    await add(db, "Cap said port 20443 is used by Robin")
    await add(db, "Cap said 203.0.113.8 is Robin's phone")
    await add(db, "Cap said port 120443 does not exist", scope="console:private:3003")  # said in someone else's chat: does not count
    notes = await mem.owner_notes(["20443", "203.0.113.8", "57519"])
    assert notes == {"20443": ["Cap said port 20443 is used by Robin"], "203.0.113.8": ["Cap said 203.0.113.8 is Robin's phone"]}


async def test_whole_server_thread_and_his_server_remarks_stay_hidden_from_others(db, clock):
    """Any sentence about the server goes completely: removing only half of it would still pass information on."""
    mem = make_memory(db, clock, FakeProvider([ok()]), share_across_chats=True)
    await MemoryRepo(db).add(kind="thread", text="Server connections: nobody from Lisbon connected, Cap says they added no one", importance=0.5,
                             scope=OWNER_CHAT.key, subject_id=OWNER, subject_name="Cap", source_from_id=1,
                             source_to_id=1, created_at=T0 - timedelta(hours=3), keywords="server city Lisbon connection")
    await MemoryRepo(db).add(kind="self", text="Finn said these entries are all mobile traffic on the server and only show the city", importance=0.5,
                             scope="self", subject_id="", subject_name="Finn", source_from_id=1, source_to_id=1,
                             created_at=T0 - timedelta(hours=3), keywords="city mobile")
    other = await mem.recall(private_msg("which cities are connected to Cap's server lately, any from Lisbon", sender="3003"), [])
    assert "Lisbon" not in other and "traffic" not in other
    mine = await mem.recall(owner("which cities are connected to the server lately, any from Lisbon"), [])
    assert "nobody from Lisbon connected" in mine
