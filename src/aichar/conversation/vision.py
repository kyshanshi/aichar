"""Image description. Inspects all images in direct chats; in group chats, only inspects images during active conversation (mentioned, quoted, or talking directly with the character).
NSFW images are viewed for the current turn only and stored in chat history as "[image]".

Pipeline per image: fetch via transport -> describe and check NSFW via the model (image_describe route, non-reasoning vision model) -> cache.
Each image uses ~1000 input tokens. Store stickers cannot be fetched and remain "[sticker]"."""
from __future__ import annotations

import base64
import json
import logging
from collections import OrderedDict

from aichar.llm_router import AllModelsFailed, ChatMessage

log = logging.getLogger(__name__)

TASK_VISION = "image_describe"
CACHE_MAX = 300
PROMPT = ("Look at this {what} and say in one sentence (at most 25 words) what is in it, the way you would casually describe it to a friend; {extra}"
          "Output only JSON: {{\"desc\": \"...\", \"nsfw\": true or false}}. "
          "nsfw is true for nudity, sexual content or gore.")


class Vision:
    def __init__(self, *, router, fetch) -> None:
        self._router = router
        self._fetch = fetch  # async (resource_id) -> (bytes, content_type) | None
        self._cache: OrderedDict[str, tuple[str, bool] | None] = OrderedDict()

    async def see(self, resource_id: str, *, sticker: bool = False) -> tuple[str, bool] | None:
        """Return (short_description, is_nsfw), or None if unavailable or unreadable. Each image is inspected only once."""
        if resource_id in self._cache:
            self._cache.move_to_end(resource_id)
            return self._cache[resource_id]
        result = await self._look(resource_id, sticker)
        self._cache[resource_id] = result
        while len(self._cache) > CACHE_MAX:
            self._cache.popitem(last=False)
        return result

    async def see_bytes(self, key: str, data: bytes, content_type: str) -> tuple[str, bool] | None:
        """A fetched image; key is used for caching so each file is inspected only once."""
        if key in self._cache:
            return self._cache[key]
        result = await self._describe(data, content_type, False)
        self._cache[key] = result
        while len(self._cache) > CACHE_MAX:
            self._cache.popitem(last=False)
        return result

    async def _look(self, resource_id: str, sticker: bool) -> tuple[str, bool] | None:
        try:
            got = await self._fetch(resource_id)
        except Exception:
            log.exception("Failed to fetch image")
            return None
        if not got:
            return None
        data, content_type = got
        return await self._describe(data, content_type, sticker)

    async def _describe(self, data: bytes, content_type: str, sticker: bool) -> tuple[str, bool] | None:
        what = "sticker" if sticker else "picture"
        extra = "for a sticker, say what expression or joke it shows; " if sticker else ""
        content = [{"type": "text", "text": PROMPT.format(what=what, extra=extra)},
                   {"type": "image_url",
                    "image_url": {"url": f"data:{content_type};base64,{base64.b64encode(data).decode()}"}}]
        try:
            result = await self._router.complete(TASK_VISION, [ChatMessage("user", content)])
        except AllModelsFailed as e:
            log.warning("Image description failed: %s", e)
            return None
        return parse(result.text)


def parse(raw: str) -> tuple[str, bool] | None:
    text = (raw or "").strip()
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
        desc = str(data.get("desc") or "").strip().replace("\n", " ")[:200]
        return (desc, bool(data.get("nsfw"))) if desc else None
    except (ValueError, AttributeError):
        return (text.replace("\n", " ")[:200], False) if text and "{" not in text else None
