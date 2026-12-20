"""Media and work-task mixin: image description, file reading, link opening, and task detection.

Inherited by ConversationService."""
from __future__ import annotations

from .common import *  # noqa: F401,F403 (re-exports shared imports and constants from common)


class MediaMixin:
    async def _see_images(self, batch: list[Entry]) -> list[Entry]:
        """Describe images and stickers in this turn (up to VISION_MAX), replacing "[image]" with "[image: description]".
        Saves descriptions back to the database for future chat history and memory consolidation; sensitive images are kept in-memory for this turn only and remain "[image]" in storage."""
        if self._vision is None:
            return batch
        out, looked = [], 0
        for e in batch:
            segs, keep, changed = list(e.msg.segments), list(e.msg.segments), False
            for i, s in enumerate(segs):
                if (s.type not in ("image", "sticker") or not s.data.get("resource_id") or s.data.get("desc")
                        or looked >= VISION_MAX):
                    continue
                looked += 1
                try:
                    seen = await self._vision.see(str(s.data["resource_id"]), sticker=s.type == "sticker")
                except Exception:
                    log.exception("Image description failed, skipping image")
                    seen = None
                if not seen:
                    continue
                desc, nsfw = seen
                segs[i] = Segment(s.type, {**s.data, "desc": desc})
                if not nsfw:
                    keep[i] = segs[i]
                changed = True
                log.info("Described image chat=%s sensitive=%s", e.msg.chat.key, nsfw)
            if changed:
                try:
                    await self._messages.update_text(e.stored_id, segments_to_text(keep))
                except Exception:
                    log.exception("Failed to save image description to chat history")
                e = dataclasses.replace(e, msg=dataclasses.replace(e.msg, segments=tuple(segs)))
            out.append(e)
        return out

    async def _links_note(self, msg: InboundMessage) -> str:
        """Automatically open links sent by the user this turn (including inside [shared link] items) and supply the content for the reply.
        Avoids relying on the model to emit [[open: url]], since it might otherwise claim the link cannot be opened without trying.
        Each URL is fetched at most once (cached in memory)."""
        if self._web is None or not hasattr(self._web, "read_link"):
            return ""
        urls = list(dict.fromkeys(_URL.findall(msg.text)))[:LINKS_MAX]
        if not urls:
            return ""
        notes = []
        for url in urls:
            if url not in self._link_cache:
                try:
                    self._link_cache[url] = await self._web.read_link(url)
                except Exception:
                    log.exception("Failed to open incoming link")
                    self._link_cache[url] = f"[You did not open their link {url[:100]}] Say honestly that you did not open it, and do not make up what is in it."
                while len(self._link_cache) > 50:
                    self._link_cache.pop(next(iter(self._link_cache)))
            notes.append(self._link_cache[url])
        return "\n".join(notes)

    async def _work_note(self, msg: InboundMessage, history: list, unprompted: bool) -> str:
        if self._work is None or unprompted:
            return ""
        try:
            return await self._work.consider(msg, history)
        except Exception:
            log.exception("Work task detection failed, ignoring for this turn")
            return ""

    async def _read_files(self, batch: list[Entry]) -> list[Entry]:
        """Receive and extract text from incoming files this turn (up to FILES_MAX), enriching "[file: name]" with a content preview.
        Saves files under the workspace's received folder; reads content only and never executes them."""
        if self._work is None and self._vision is None:
            return batch
        out, n = [], 0
        for e in batch:
            segs, changed = list(e.msg.segments), False
            for i, s in enumerate(segs):
                if s.type != "file" or not s.data.get("file_id") or s.data.get("desc") or n >= FILES_MAX:
                    continue
                n += 1
                kind = _file_kind(str(s.data.get("name") or ""))
                if kind == "image":  # Route images sent as files through image description
                    desc = await self._see_image_file(e.msg, dict(s.data))
                elif kind in ("audio", "video"):  # Label unreadable audio/video honestly so the character does not fabricate their contents
                    desc = f"(this is {'an audio' if kind == 'audio' else 'a video'} file, you cannot {'listen to' if kind == 'audio' else 'watch'} it and only know its name)"
                else:
                    try:
                        got = await self._work.receive_file(e.msg, dict(s.data)) if self._work is not None else None
                    except Exception:
                        log.exception("Failed to receive file, skipping")
                        got = None
                    desc = (got[1].replace("\n", " ").strip() or "(no text could be read)") if got else "(this file could not be opened or is too large, not read)"
                segs[i] = Segment("file", {**s.data, "desc": desc[:300]})
                changed = True
            if changed:
                try:
                    await self._messages.update_text(e.stored_id, segments_to_text(segs))
                except Exception:
                    log.exception("Failed to save file content to chat history")
                e = dataclasses.replace(e, msg=dataclasses.replace(e.msg, segments=tuple(segs)))
            out.append(e)
        return out

    async def _see_image_file(self, msg: InboundMessage, data: dict) -> str:
        """Download an image sent as a file (up to 8 MB), run image description, and return a summary for the "[file: ..., preview: ...]" tag."""
        fetch = getattr(self._transport, "fetch_file", None)
        if self._vision is None or fetch is None:
            return "(this is an image file and you cannot open it here)"
        try:
            raw = await fetch(msg.chat, data, 8 * 1024 * 1024)
            seen = await self._vision.see_bytes(f"file:{data.get('file_id')}", raw, _IMAGE_TYPES.get(
                str(data.get("name") or "").rsplit(".", 1)[-1].lower(), "image/jpeg")) if raw else None
        except Exception:
            log.exception("Failed to describe image file")
            seen = None
        if not seen:
            return "(this is an image file, not opened)"
        log.info("Described image file chat=%s sensitive=%s", msg.chat.key, seen[1])
        return f"(image: {seen[0]})" if not seen[1] else "(an image, a bit explicit)"
