"""Internal event types.

Must stay free of platform-specific fields or types.
The transport translates protocol events into these types; core only handles these."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

ChatType = Literal["private", "group"]

# Message segment types recognized by core; unknown transport segments map to "unknown" instead of being dropped
SEGMENT_PLACEHOLDER = {
    "image": "[image]",
    "sticker": "[sticker]",
    "face": "[sticker]",
    "voice": "[voice message]",
    "video": "[video]",
    "file": "[file]",
    "share": "[shared link]",
    "reply": "",
    "mention": "",
    "unknown": "[unsupported message]",
}


@dataclass(frozen=True, slots=True)
class Segment:
    type: str  # text / image / sticker / face / mention / reply / voice / video / file / unknown
    data: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def text(content: str) -> "Segment":
        return Segment("text", {"text": content})


def segments_to_text(segments: list[Segment] | tuple[Segment, ...]) -> str:
    """Flatten message segments into plain text for the model, using placeholders for non-text items."""
    parts: list[str] = []
    for seg in segments:
        if seg.type == "text":
            parts.append(str(seg.data.get("text", "")))
        elif seg.type == "mention":
            name = seg.data.get("name")
            parts.append(f"@{name} " if name else "")
        elif seg.type in ("image", "sticker") and seg.data.get("desc"):
            # Image description: attach a short caption for inspected images
            parts.append(f"[{'sticker' if seg.type == 'sticker' else 'image'}: {seg.data['desc']}]")
        elif seg.type == "file" and seg.data.get("name"):
            # File: include leading content if readable, or at least the filename otherwise
            desc = seg.data.get("desc")
            parts.append(f"[file: {seg.data['name']}, starts with: {desc}]" if desc else f"[file: {seg.data['name']}]")
        elif seg.type == "share":
            # Shared link: [shared link (site): title url]
            d = seg.data
            app = f" ({d['app']})" if d.get("app") else ""
            body = " ".join(x for x in (d.get("title"), d.get("desc"), d.get("url")) if x)
            parts.append(f"[shared{app}: {body}]" if body else f"[shared link{app}]")
        elif seg.type in ("sticker", "face") and seg.data.get("name"):
            parts.append(f"[sticker: {seg.data['name']}]")
        elif seg.type == "reply":
            # Quoted reply: include the original text if available, otherwise use a generic placeholder
            who, quoted = seg.data.get("who"), seg.data.get("text")
            parts.append(f"[quoting {who}: {quoted}] " if who and quoted else
                         f"[quoted a message from {who}] " if who else "[quoted a message] ")
        else:
            parts.append(SEGMENT_PLACEHOLDER.get(seg.type, SEGMENT_PLACEHOLDER["unknown"]))
    return "".join(parts).strip()


@dataclass(frozen=True, slots=True)
class ChatRef:
    """Address of a conversation: platform, direct chat or group chat, and peer/group ID."""

    platform: str
    chat_type: ChatType
    chat_id: str

    @property
    def key(self) -> str:
        return f"{self.platform}:{self.chat_type}:{self.chat_id}"


@dataclass(frozen=True, slots=True)
class InboundMessage:
    chat: ChatRef
    sender_id: str
    sender_name: str
    segments: tuple[Segment, ...]
    mentioned_me: bool  # Always True in direct chat; in group chat, True when the character is mentioned or replied to
    platform_msg_id: str
    sent_at: datetime  # Timezone-aware
    sender_is_friend: bool = True  # Whether the sender is on the character's friend list (set by transport; unused in group chat)

    @property
    def text(self) -> str:
        return segments_to_text(self.segments)


@dataclass(frozen=True, slots=True)
class OutboundMessage:
    chat: ChatRef
    segments: tuple[Segment, ...]

    @property
    def text(self) -> str:
        return segments_to_text(self.segments)


@dataclass(frozen=True, slots=True)
class TransportStatus:
    """Transport online/offline status event. Disconnects are expected and core must keep running."""

    platform: str
    online: bool
    detail: str = ""


@dataclass(frozen=True, slots=True)
class MessageRecalled:
    """Notification that a peer recalled a message. platform_msg_id matches InboundMessage."""

    chat: ChatRef
    sender_id: str
    platform_msg_id: str


@dataclass(frozen=True, slots=True)
class ReplySent:
    chat: ChatRef
    in_reply_to: str  # platform_msg_id of the inbound message
    text: str
