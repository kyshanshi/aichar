"""Looking things up on the owner's server. Uses a fake MCP server (httpx MockTransport), no network."""
import json
import random

import httpx

from aichar.character import PromptBuilder
from aichar.conversation import ConversationService
from aichar.core.config import ConversationConfig, McpServerConfig, ToolsConfig
from aichar.event_bus import EventBus
from aichar.storage import MessageRepo
from aichar.tools import McpClient, ToolService

from .conftest import FakeProvider, make_router, ok, private_msg
from .test_humanlike import PERSONA

OWNER = "1001"
TOOLS = [
    {"name": "load_average", "description": "show the system load", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "port_report", "description": "summary per server",
     "inputSchema": {"type": "object", "properties": {"port": {"type": "integer"}}, "required": ["port"]}},
    {"name": "restart_service", "description": "restart x-ui", "inputSchema": {"type": "object", "properties": {}}},
]


class FakeMcp:
    """A fake MCP server: records the requests it gets; with sse=True it answers as an event stream."""

    def __init__(self, sse=False, status=200):
        self.sse, self.status = sse, status
        self.calls: list[tuple[str, dict]] = []
        self.auth: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.auth.append(request.headers.get("authorization", ""))
        if self.status != 200:
            return httpx.Response(self.status)
        method = body["method"]
        if "id" not in body:
            return httpx.Response(202)
        if method == "initialize":
            result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "x"}}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            self.calls.append((body["params"]["name"], body["params"]["arguments"]))
            text = {"load_average": "1 min 0.12, 5 min 0.20, 15 min 0.18",
                    "port_report": "port 443: 2 IPs online"}.get(body["params"]["name"], "restarted")
            result = {"content": [{"type": "text", "text": text}], "isError": False}
        else:
            result = {}
        msg = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        headers = {"mcp-session-id": "s1"}
        if self.sse:
            return httpx.Response(200, headers={**headers, "content-type": "text/event-stream"},
                                  text=f"event: message\ndata: {json.dumps(msg)}\n\n")
        return httpx.Response(200, headers=headers, json=msg)


def make_tools(db, clock, provider, fake, allow=("load_average", "port_report", "restart_service")):
    cfg = ToolsConfig(enabled=True, mcp={"server": McpServerConfig(url="http://mcp.test/mcp", allow=list(allow))})
    client = McpClient("http://mcp.test/mcp", token="t0k", transport=httpx.MockTransport(fake.handler))
    return ToolService(config=cfg, router=make_router(db, clock, provider), owner_ids={"fake": OWNER},
                       owner_title="Cap", persona_name="Finn", clients={"server": client})


def pick(*calls):
    return ok(json.dumps({"calls": [{"tool": t, "args": a} for t, a in calls]}, ensure_ascii=False))


async def test_client_speaks_mcp_over_json_and_event_stream():
    for sse in (False, True):
        fake = FakeMcp(sse=sse)
        c = McpClient("http://mcp.test/mcp", token="t0k", transport=httpx.MockTransport(fake.handler))
        assert [t["name"] for t in await c.list_tools()] == ["load_average", "port_report", "restart_service"]
        assert await c.call("load_average", {}) == "1 min 0.12, 5 min 0.20, 15 min 0.18"
        assert set(fake.auth) == {"Bearer t0k"}
        await c.aclose()


async def test_owner_asks_and_he_looks_it_up_with_read_only_tools(db, clock):
    fake = FakeMcp()
    provider = FakeProvider([pick(("server.load_average", {}), ("server.restart_service", {})), pick()])
    tools = make_tools(db, clock, provider, fake)
    text = await tools.gather(private_msg("how's the server load", sender=OWNER))
    assert "[You just checked Cap's server]" in text and "0.12" in text
    assert fake.calls == [("load_average", {})]  # a restart is never called even if the model picks it (the name looks like a change, so it is refused even when listed in allow)
    prompt = provider.calls[0]["messages"][0].content
    assert "server.load_average" in prompt and "server.port_report(port:integer)" in prompt
    assert "restart_service" not in prompt  # the model does not even see it


async def test_second_round_can_use_what_the_first_round_found(db, clock):
    fake = FakeMcp()
    provider = FakeProvider([pick(("server.load_average", {})), pick(("server.port_report", {"port": 443})), pick()])
    tools = make_tools(db, clock, provider, fake)
    text = await tools.gather(private_msg("who's using the server right now", sender=OWNER))
    assert fake.calls == [("load_average", {}), ("port_report", {"port": 443})]
    assert "Already looked up" in provider.calls[1]["messages"][0].content and "2 IPs online" in text


async def test_only_owner_and_only_when_it_sounds_like_a_server_question(db, clock):
    fake = FakeMcp()
    provider = FakeProvider([pick(("server.load_average", {}))])
    tools = make_tools(db, clock, provider, fake)
    assert await tools.gather(private_msg("how's the server load", sender="3003")) == ""  # someone else asks: no lookup
    assert await tools.gather(private_msg("what's for dinner", sender=OWNER)) == ""  # no related words: no lookup and no model call
    assert provider.calls == [] and fake.calls == []


async def test_nothing_needed_or_server_down_is_said_honestly(db, clock):
    tools = make_tools(db, clock, FakeProvider([pick()]), FakeMcp())
    # the model says no lookup is needed: only a line saying it can look but not touch, so that it does not pretend to have restarted the server
    note = await tools.gather(private_msg("restart the server for me", sender=OWNER))
    assert note.startswith("[Server]") and "only look, not touch" in note and "[You just checked Cap's server]" not in note
    down = make_tools(db, clock, FakeProvider([pick(("server.load_average", {}))]), FakeMcp(status=401))
    text = await down.gather(private_msg("how's the server load", sender=OWNER))
    assert "The server cannot be reached" in text and "do not make up results" in text


async def test_results_reach_the_reply_prompt(db, clock, transport):
    fake = FakeMcp()
    provider = FakeProvider([pick(("server.load_average", {})), pick(), ok("nah it's low, only 0.12 over the last minute")])
    tools = make_tools(db, clock, provider, fake)
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
        rng=random.Random(0), tools=tools)
    await bus.publish(private_msg("how's the server load", sender=OWNER))
    assert [m.text for m in transport.sent] == ["nah it's low, only 0.12 over the last minute"]
    assert "[You just checked Cap's server]" in provider.calls[-1]["messages"][-1].content


# ------------------------------------------------------------------ follow-ups are looked up too; the character can ask for a lookup itself with [[server]]
async def test_follow_up_without_keywords_still_counts_when_the_talk_is_about_the_server(db, clock):
    from aichar.storage import MessageRepo as _MR
    fake = FakeMcp()
    provider = FakeProvider([pick(("server.port_report", {"port": 443})), pick()])
    tools = make_tools(db, clock, provider, fake)
    msg = private_msg("I want to know about everyone who's connected right now", sender=OWNER)
    assert tools.wants(msg)  # "connected" counts too
    later = private_msg("so where are they all", sender=OWNER, msg_id="9")
    assert not tools.wants(later)
    history = [type("H", (), {"text": "who's using the server right now", "role": "user"})()]
    assert tools.wants(later, history)  # the talk was about the server: a follow-up is looked up as well
    text = await tools.gather(later, history)
    assert "2 IPs online" in text and "who's using the server right now" in provider.calls[0]["messages"][0].content


def test_hint_only_for_owner_private(db, clock):
    tools = make_tools(db, clock, FakeProvider([pick()]), FakeMcp())
    assert "[[server]]" in tools.hint(private_msg("you there?", sender=OWNER))
    assert "do not say “I just checked”" in tools.hint(private_msg("you there?", sender=OWNER))
    assert tools.hint(private_msg("you there?", sender="3003")) == ""


async def test_he_can_ask_to_look_it_up_himself(db, clock, transport):
    fake = FakeMcp()
    provider = FakeProvider([ok("[[server]]"), pick(("server.load_average", {})), pick(), ok("had a look, load is only 0.12")])
    tools = make_tools(db, clock, provider, fake)
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
        rng=random.Random(0), tools=tools)
    await bus.publish(private_msg("and now?", sender=OWNER))  # no keywords: the character decides by itself to look
    assert [m.text for m in transport.sent] == ["had a look, load is only 0.12"]
    assert fake.calls == [("load_average", {})]
    assert "[[server]]" in provider.calls[0]["messages"][-1].content  # the first call offered this command
    assert "[You just checked Cap's server]" in provider.calls[-1]["messages"][-1].content


async def test_others_cannot_trigger_a_server_lookup_with_the_command(db, clock, transport):
    fake = FakeMcp()
    provider = FakeProvider([ok("[[server]]let me see")])
    tools = make_tools(db, clock, provider, fake)
    bus = EventBus()
    conf = ConversationConfig(reply_delay_min_s=0, reply_delay_max_s=0, typing_chars_per_s=0, merge_quiet_s=0)
    ConversationService(
        bus=bus, transport=transport, router=make_router(db, clock, provider), messages=MessageRepo(db),
        prompts=PromptBuilder(PERSONA, conf.max_reply_chars, {"fake": OWNER}), clock=clock, config=conf,
        rng=random.Random(0), tools=tools)
    await bus.publish(private_msg("check the server for me", sender="3003"))
    assert fake.calls == [] and [m.text for m in transport.sent] == ["let me see"]  # no lookup, and the command is not sent either
