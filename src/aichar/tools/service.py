"""Let the character look up information for the owner via MCP servers.

Standing rules: owner-only, read-only tools only.
- Considered only in the owner's direct chat when the message matches `tools.trigger`; ignored for other users.
- Only tools listed in each server's allow list are exposed; mutating names (restart/delete/stop/kill/set/update/write...)
  are always rejected even if allowlisted. restart_service is not allowed.
- Tool selection uses the model (route tool_pick, falling back to chat_reply), up to 2 rounds and 3 calls per round;
  raw output is placed in [Current situation] so the character summarizes it naturally. On error, report failure rather than fabricating."""
from __future__ import annotations

import json
import logging
import ipaddress
import re

from aichar.core.terms import fill
from aichar.core.config import ToolsConfig, read_secret
from aichar.conversation.advisor import TOOL_COMMAND
from aichar.core.events import InboundMessage
from aichar.llm_router import AllModelsFailed, ChatMessage, LLMRouter

from .mcp_client import McpClient, McpError

log = logging.getLogger(__name__)

TASK_PICK = "tool_pick"
_WRITE_LIKE = re.compile(r"restart|reboot|delete|remove|stop|kill|set|update|write|create|exec|run|install|drop",
                         re.I)
MAX_ROUNDS = 2
MAX_CALLS = 3
MAX_RESULT_CHARS = 1500

PICK_PROMPT = """Recent chat between {me} and {owner}:
{recent}
{owner} just said in direct chat: “{text}”
{me} can use these read-only tools to check {owner}'s server (format: server.tool(arguments): description):
{tools}
{done}
Which tools are still needed to answer {owner}? At most {n}. Output only JSON: {{"calls": [{{"tool": "server.tool", "args": {{arguments}}}}]}}.
If {owner} asks about the current state of the server (who is connected, from where, load, traffic...), look it up, even when it continues the chat above or is phrased as "can you check".
Output {{"calls": []}} only for small talk or when enough has been looked up already. Use only arguments listed in the descriptions."""


def public_ips(text: str, limit: int = 20) -> list[str]:
    """Deduplicated public IP addresses extracted from text in order of appearance."""
    out: list[str] = []
    for raw in re.findall(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", text):
        try:
            if ipaddress.ip_address(raw).is_global and raw not in out:
                out.append(raw)
        except ValueError:
            continue
    return out[:limit]


class ToolService:
    def __init__(self, *, config: ToolsConfig, router: LLMRouter, owner_ids: dict[str, str], owner_title: str,
                 persona_name: str, clients: dict[str, McpClient] | None = None, notes=None) -> None:
        # notes: async (keys) -> {ip_or_port: [owner notes]} from memory, attached when a known IP/port appears
        self._notes = notes
        self._cfg = config
        self._router = router
        self._owner_ids = owner_ids
        self._owner = owner_title or "the owner"
        self._me = persona_name
        self._trigger = re.compile(config.trigger) if config.trigger else None
        self._clients: dict[str, McpClient] = clients if clients is not None else {}
        if clients is None:
            for name, s in config.mcp.items():
                url = s.resolved_url()
                if not url:
                    continue
                token = read_secret(s.token_env) if s.token_env else ""
                self._clients[name] = McpClient(url, token=token, timeout_s=s.timeout_s, proxy=s.proxy or None)
        self._tools: dict[str, dict] | None = None  # "server.tool" -> tool definition (allowlisted tools only)

    async def aclose(self) -> None:
        for c in self._clients.values():
            await c.aclose()

    def owner_private(self, msg: InboundMessage) -> bool:
        return (bool(self._clients) and msg.chat.chat_type == "private"
                and bool(msg.sender_id) and self._owner_ids.get(msg.chat.platform) == msg.sender_id)

    def wants(self, msg: InboundMessage, history: list | None = None) -> bool:
        """Heuristic check (no model call) for whether to run a lookup: owner direct chat plus server context in this or recent messages.
        Catches follow-ups without trigger keywords (e.g., "I want to see everything connected right now") so the character does not fabricate a check."""
        if not self.owner_private(msg) or self._trigger is None:
            return False
        recent = " ".join(h.text for h in (history or [])[-4:])
        return bool(self._trigger.search(msg.text) or self._trigger.search(recent))

    def hint(self, msg: InboundMessage) -> str:
        """Prompt hint for owner direct chat: output only [[server]] when a server check is needed and no results are available yet."""
        if not self.owner_private(msg):
            return ""
        return (f"[Server] You can check {self._owner}'s server (who is connected, load, traffic, service status). "
                f"If {self._owner} asks about it and there is no fresh result here, output only the line {TOOL_COMMAND} this time and you will get the result. "
                "If you did not look, do not say “I just checked” or “looked again”.")

    def allowed(self, server: str, tool: str) -> bool:
        s = self._cfg.mcp.get(server)
        return s is not None and tool in s.allow and not _WRITE_LIKE.search(tool)

    async def _load_tools(self) -> dict[str, dict]:
        if self._tools is not None:
            return self._tools
        tools: dict[str, dict] = {}
        for name, client in self._clients.items():
            try:
                for t in await client.list_tools():
                    if self.allowed(name, t.get("name", "")):
                        tools[f"{name}.{t['name']}"] = t
            except McpError as e:
                log.warning("Failed to load MCP tool list server=%s err=%s", name, e)
        if tools:
            self._tools = tools  # Cache only on success so failures retry next time
        return tools

    @staticmethod
    def _describe(key: str, t: dict) -> str:
        props = (t.get("inputSchema") or {}).get("properties") or {}
        req = set((t.get("inputSchema") or {}).get("required") or [])
        args = ", ".join(f"{p}{'' if p in req else '?'}:{v.get('type', '')}" for p, v in props.items())
        return f"- {key}({args}) - {t.get('description', '')}"

    async def gather(self, msg: InboundMessage, history: list | None = None, force: bool = False) -> str:
        """Select and invoke MCP tools for the owner and return a prompt snippet (or error note / empty string).
        force=True: triggered explicitly by [[server]] in the character's reply (still owner direct chat only)."""
        if not (self.owner_private(msg) if force else self.wants(msg, history)):
            return ""
        recent = "\n".join(f"{'$ME' if h.role == 'assistant' else self._owner}: {h.text[:200]}"
                           for h in (history or [])[-6:]) or "(nothing)"
        tools = await self._load_tools()
        if not tools:
            return f"[Checking {self._owner}'s server] The server cannot be reached right now, so nothing was looked up. Say honestly that it did not work, do not make up results."
        listing = "\n".join(self._describe(k, t) for k, t in tools.items())
        can_do = (f"[Server] You can look at {self._owner}'s server (load, disk, connections, traffic, service status, logs), "
                  f"but only look, not touch: you cannot restart, change settings or delete anything. {self._owner} has to do that; do not say you did it. "
                  f"It is {self._owner}'s own server, so give the raw information asked for (full IPs, ports, logs) without hiding or masking it.")
        results: list[tuple[str, str]] = []
        for _ in range(MAX_ROUNDS):
            done = ("Already looked up:\n" + "\n".join(f"- {k} -> {v[:1200]}" for k, v in results)) if results else ""
            prompt = PICK_PROMPT.format(me=self._me, owner=self._owner, text=msg.text[:300], tools=listing,
                                        done=done, n=MAX_CALLS, recent=recent)
            if force and not results:
                prompt += "\n($ME has already decided to check: pick at least the most relevant tool.)"
            calls = await self._pick(prompt)
            if not calls:
                break
            for key, args in calls[:MAX_CALLS]:
                results.append((f"{key}({json.dumps(args, ensure_ascii=False)})", await self._call(key, args, tools)))
        if not results:
            return can_do
        body = "\n".join(f"- {k}:\n{v}" for k, v in results)
        return (f"{can_do}\n[You just checked {self._owner}'s server] (Raw results below. Tell {self._owner} the part that matters in plain words, "
                f"do not paste it all, rough numbers are fine; if something failed, say so and do not make it up)\n{body}")

    async def _pick(self, prompt: str) -> list[tuple[str, dict]]:
        task = TASK_PICK if self._router.has_route(TASK_PICK) else "chat_reply"
        try:
            r = await self._router.complete(task, [ChatMessage("user", prompt)])
        except AllModelsFailed as e:
            log.warning("Tool selection failed err=%s", e)
            return []
        text = r.text.strip()
        try:
            data = json.loads(text[text.index("{"): text.rindex("}") + 1])
        except ValueError:
            log.warning("Failed to parse tool selection output: %s", text[:100])
            return []
        out = []
        for c in data.get("calls") or []:
            if isinstance(c, dict) and isinstance(c.get("tool"), str):
                out.append((c["tool"].strip(), c.get("args") if isinstance(c.get("args"), dict) else {}))
        return out

    async def _call(self, key: str, args: dict, tools: dict[str, dict]) -> str:
        server, _, tool = key.partition(".")
        if key not in tools or not self.allowed(server, tool):
            log.warning("Rejected non-allowlisted tool %s", key)
            return "(this one is not allowed)"
        try:
            text = await self._clients[server].call(tool, args)
        except McpError as e:
            log.warning("Tool call failed %s err=%s", key, e)
            return f"(lookup failed: {e})"
        log.info("Server lookup tool=%s chars=%d", key, len(text))
        out = text[:MAX_RESULT_CHARS] + ("... (rest omitted)" if len(text) > MAX_RESULT_CHARS else "")
        return out + await self._who(text)

    async def _who(self, text: str) -> str:
        """Attach owner-recorded ownership notes for IPs and ports in the output; omit unknown ones so the character does not guess."""
        if self._notes is None:
            return ""
        keys = list(dict.fromkeys(re.findall(r"(?i)\bport\b\s*:?\s*(\d{2,5})", text) + public_ips(text)))
        if not keys:
            return ""
        try:
            notes = await self._notes(keys)
        except Exception:
            log.exception("Failed to look up owner notes for IPs/ports")
            return ""
        if not notes:
            return fill("\n$OWNER never told you whose IPs and ports these are, so do not guess; if $OWNER wants you to remember, they can tell you.")
        lines = [f"{k}: " + "; ".join(v) for k, v in notes.items()]
        return (fill("\nWhat you remember $OWNER telling you (whose IPs and ports these are; IPs on mobile networks change, and you cannot recognise someone after that):\n"
                + "\n".join(lines)))
