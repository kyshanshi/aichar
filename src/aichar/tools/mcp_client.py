"""Minimal MCP client (Streamable HTTP) built on the project's existing httpx dependency.

Implements only the needed steps: initialize -> tools/list -> tools/call. Handles both JSON and SSE (event-stream) responses.
Secrets are read only from environment variables (.env), never stored in config files or logged."""
from __future__ import annotations

import json
import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)
PROTOCOL = "2025-03-26"


class McpError(Exception):
    pass


class McpClient:
    def __init__(self, url: str, *, token: str = "", timeout_s: float = 20.0, proxy: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._url = url
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._http = httpx.AsyncClient(headers=headers, timeout=timeout_s, proxy=proxy, trust_env=False,
                                       transport=transport)
        self._session = ""
        self._ready = False
        self._next_id = 0

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _rpc(self, method: str, params: dict | None = None, *, notify: bool = False) -> Any:
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self._next_id += 1
            body["id"] = self._next_id
        headers = {"Mcp-Session-Id": self._session} if self._session else {}
        if self._ready:
            headers["MCP-Protocol-Version"] = PROTOCOL
        try:
            r = await self._http.post(self._url, json=body, headers=headers)
        except httpx.HTTPError as e:
            raise McpError(f"cannot connect: {type(e).__name__}") from e
        if r.status_code in (401, 403):
            raise McpError(f"not authorised (HTTP {r.status_code}), check the token in .env")
        if r.status_code >= 400:
            raise McpError(f"HTTP {r.status_code}")
        if sid := r.headers.get("mcp-session-id"):
            self._session = sid
        if notify:
            return None
        msg = self._parse(r, body["id"])
        if "error" in msg:
            raise McpError(f"{method} failed: {msg['error'].get('message', msg['error'])}")
        return msg.get("result")

    @staticmethod
    def _parse(r: httpx.Response, want_id: int) -> dict:
        ctype = r.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            for line in r.text.splitlines():
                if line.startswith("data:"):
                    try:
                        msg = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if isinstance(msg, dict) and msg.get("id") == want_id:
                        return msg
            raise McpError("no result for this request in the server's event stream")
        try:
            return r.json()
        except ValueError as e:
            raise McpError("the server did not return JSON") from e

    async def _ensure(self) -> None:
        if self._ready:
            return
        await self._rpc("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                       "clientInfo": {"name": "aichar", "version": "1"}})
        await self._rpc("notifications/initialized", notify=True)
        self._ready = True

    async def list_tools(self) -> list[dict]:
        await self._ensure()
        return list((await self._rpc("tools/list", {}) or {}).get("tools", []))

    async def call(self, name: str, args: dict) -> str:
        """Call a tool and return its text result. Re-initializes and retries once if the session expires (HTTP 404)."""
        for attempt in range(2):
            await self._ensure()
            try:
                res = await self._rpc("tools/call", {"name": name, "arguments": args}) or {}
                break
            except McpError as e:
                if attempt == 0 and "HTTP 404" in str(e):
                    self._ready, self._session = False, ""
                    continue
                raise
        parts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
        if not parts and res.get("structuredContent") is not None:
            parts = [json.dumps(res["structuredContent"], ensure_ascii=False)]
        text = "\n".join(p for p in parts if p).strip()
        if res.get("isError"):
            raise McpError(f"tool error: {text[:200]}")
        return text
