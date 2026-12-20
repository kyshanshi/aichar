"""Loading the configuration.

- Everything that is not secret is in YAML.
- Secrets never go into YAML: it only names the environment variable (such as api_key_env: LLM_API_KEY),
  and the value comes from the environment or from .env in the project root.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator


class TransportConfig(BaseModel):
    kind: Literal["console"] = "console"  # To add a new platform, implement a Transport and register it here and in app.build_transport


class GroupPermission(BaseModel):
    """Permissions for a group chat.
    - watch: read messages in this group and reply when mentioned.
    - interject: speak up without being mentioned (requires watch).
    Neither enabled = ignore the group completely, even when mentioned."""

    watch: bool = False
    interject: bool = False

    @model_validator(mode="after")
    def _check(self) -> "GroupPermission":
        if self.interject and not self.watch:
            raise ValueError("interject: true also needs watch: true")
        return self


class ConversationConfig(BaseModel):
    history_turns: int = 30  # Number of recent messages passed to the model (by message count, not turns)
    # Who to reply to in direct chat: friends_only (ignore non-friend/temp chats) or everyone
    private_reply: Literal["friends_only", "everyone"] = "friends_only"
    # Group ID -> permissions; unlisted groups have neither permission
    groups: dict[str, GroupPermission] = Field(default_factory=dict)

    @field_validator("groups", mode="before")
    @classmethod
    def _groups_none(cls, v):
        # YAML parses all-commented groups: as None and unquoted group IDs as ints
        return {str(k): val for k, val in (v or {}).items()}
    name_is_a_call: bool = True  # In watched groups, mentioning the character's name in text counts as addressing it (no @ needed)
    interject_cooldown_s: float = 600.0  # Minimum seconds between two interjections in the same group
    interject_max_per_day: int = 8  # Maximum interjections per day in the same group
    # Minimum seconds between interjection model checks in the same group (counting skips) to prevent busy groups from burning tokens
    interject_attempt_cooldown_s: float = Field(default=90.0, ge=0)
    # Follow-up window (seconds) in group chat: messages from someone it just talked to count as direct replies, bypassing interject cooldowns
    continue_window_s: float = Field(default=180.0, ge=0)
    max_reply_chars: int = 900
    max_reply_parts: int = 3  # Max message parts to split a single reply into
    reply_delay_min_s: float = 1.0  # Random delay before starting to "type"
    reply_delay_max_s: float = 3.0
    typing_chars_per_s: float = 18.0  # Simulated typing speed: extra delay per message based on length; 0 disables
    typing_delay_max_s: float = 8.0  # Maximum typing delay for a single message
    # -- Human-like pacing and phrasing (disabled by default in code; enable in settings.yaml) --
    read_chars_per_s: float = Field(default=0.0, ge=0)  # Simulated reading speed: longer incoming messages delay typing start; 0 disables
    read_delay_max_s: float = Field(default=6.0, ge=0)  # Maximum simulated reading delay in seconds
    slow_start_chance: float = Field(default=0.0, ge=0, le=1)  # Probability of "not seeing right away" for the first direct message after a quiet gap
    slow_start_gap_s: float = Field(default=600.0, ge=0)  # Elapsed time since the character's last reply to count as a quiet gap
    slow_start_min_s: float = Field(default=20.0, ge=0)  # Random delay range when replying late (capped by defer_max_s)
    slow_start_max_s: float = Field(default=110.0, ge=0)
    style_filter: bool = False  # Ask the model to rewrite once when a reply looks non-human (code blocks, lists, assistant tone, or repetition)
    insight: bool = False  # Think-first pass: run an observer analysis before replying (chat_insight route)
    # Directory for daily per-turn traces (first draft, checks, final output); empty disables
    turn_log_dir: str = ""
    turn_log_days: int = Field(default=7, ge=1)
    # Run draft review against review_rules_file before sending (reply_review route); formatting issues are checked in code
    review: bool = False
    # Also run draft review on proactive messages (outreach, good morning/night)
    # Only applies when review is enabled; False sends proactive messages directly
    review_proactive: bool = True
    # Recalling the character's own messages
    # log = record intent in recall_log without recalling; on = recall unless already replied to, an image, or >2 min old; off = disabled
    self_recall: Literal["off", "log", "on"] = "log"
    look_back: bool = False  # Post-send check for hard errors in direct chat; logs only when self_recall=log
    recall_log: str = ""  # Path to recall intent log (jsonl); empty writes to app log only
    paren_actions: bool = True  # Parenthetical roleplay: let the character reply with a parenthetical action when the user uses one
    # Impersonation guard: strict also catches obfuscated fake tags (full-width/braces/angle brackets/multiline/spaced) and fake owner nicknames; legacy uses only the basic regex
    injection_guard: Literal["strict", "basic"] = "strict"
    review_rules_file: str = "config/reply_rules.md"
    # Image description: inspect all direct-chat images and addressed group images; view NSFW without storing. Requires image_describe route
    vision: bool = False
    # Owner's standing rules markdown file, included on every reply; updated when the owner adds ("don't ... anymore") or lifts ("that's fine now") a rule in direct chat
    owner_rules: bool = False
    owner_rules_file: str = "data/rules.md"
    merge_quiet_s: float = Field(default=3.0, ge=0, le=15)  # Wait for consecutive messages from the same sender to finish
    merge_burst_quiet_s: float = Field(default=0.0, ge=0, le=15)  # Debounce duration after 2+ consecutive messages (0 uses the base delay)
    merge_max_wait_s: float = Field(default=12.0, ge=0, le=60)
    merge_max_messages: int = Field(default=32, ge=1, le=100)
    defer_max_s: float = Field(default=120.0, ge=0, le=600)  # Defer at most once per turn
    pending_expiry_s: float = Field(default=1800.0, ge=60, le=86400)  # Do not backfill stale messages on restart

    @model_validator(mode="after")
    def _check_delay(self) -> "ConversationConfig":
        if self.reply_delay_min_s > self.reply_delay_max_s:
            raise ValueError("reply_delay_min_s cannot be larger than reply_delay_max_s")
        if self.merge_max_wait_s < self.merge_quiet_s:
            raise ValueError("merge_max_wait_s cannot be smaller than merge_quiet_s")
        return self


class ProviderConfig(BaseModel):
    base_url: str = ""  # OpenAI-compatible base URL, up to /v1
    api_key_env: str = ""  # Env var name holding the API key; leave empty for keyless local servers
    proxy: str | None = None  # e.g. http://127.0.0.1:8080; empty connects directly (ignores system proxy env vars)


class ModelConfig(BaseModel):
    provider: str
    model: str
    # Price per million tokens for cost estimation (use any consistent currency)
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0
    # Extra request body parameters, e.g. {"thinking": {"type": "enabled"}} to enable reasoning
    extra_body: dict = Field(default_factory=dict)
    # Per-model timeout in seconds; falls back to the route timeout if unset
    timeout_s: float | None = None
    # Per-model retry count; falls back to route default if unset (set 0 to fail over immediately on local models)
    retries: int | None = None


class RouteConfig(BaseModel):
    models: list[str]  # Tried in order: first is primary, the rest are fallbacks
    max_tokens: int = 512
    temperature: float = 0.8
    timeout_s: float = 40.0
    retries: int = 1  # Retries per model on failure


class LLMConfig(BaseModel):
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    routes: dict[str, RouteConfig] = Field(default_factory=dict)
    switch_file: str = "data/model_switch.json"  # File for hot-swapping models without restarting

    @model_validator(mode="after")
    def _check_refs(self) -> "LLMConfig":
        for name, m in self.models.items():
            if m.provider not in self.providers:
                raise ValueError(f"model {name} refers to an unknown provider: {m.provider}")
        for task, r in self.routes.items():
            if not r.models:
                raise ValueError(f"task {task} has no models")
            for m in r.models:
                if m not in self.models:
                    raise ValueError(f"task {task} refers to an unknown model: {m}")
        return self


class EmotionConfig(BaseModel):
    # off = disabled; observe = compute and log only; on = inject state into prompts to influence replies
    mode: Literal["off", "observe", "on"] = "off"
    db_path: str = "data/emotion.db"  # Separate database file for the emotion engine
    llm_appraisal: bool = True  # Whether to call the model when lexicon rules cannot classify a message (requires emotion_appraise route)
    # Appraise every message addressed to the character with the model, since lexicon matching alone misses most emotional cues
    appraise_all: bool = False

    @field_validator("mode", mode="before")
    @classmethod
    def _yaml_bool(cls, v):
        # Convert YAML's unquoted on/off booleans back to strings to avoid config footguns
        return {True: "on", False: "off"}.get(v, v) if isinstance(v, bool) else v


class MemoryConfig(BaseModel):
    enabled: bool = False
    consolidate_every: int = 24  # Number of unconsolidated messages in a chat that triggers consolidation (one model call)
    # In watch-only groups, only record segments around messages where the character spoke
    quiet_groups_own_only: bool = True
    quiet_before: int = 15  # Number of preceding group messages to include as context before each reply
    quiet_after: int = 10  # Number of following group messages to include as context
    min_batch: int = 4  # Minimum messages required to consolidate (unless consolidate_every is reached)
    idle_hours: float = 3.0  # Consolidate a partial batch once its oldest message reaches this age
    idle_minutes: float = 30.0  # Consolidate a direct chat after this idle period without waiting for the next message
    episode_recent: int = 3  # Number of recent conversation summaries from this chat to include per reply
    owner_sees_others: bool = True  # In the owner's direct chat, include summaries of who else recently messaged it and what about
    others_window_hours: float = 36.0  # Lookback window for recent direct-chat summaries shared with the owner
    # Disable per-chat privacy isolation so memories from any chat can surface in other chats when relevant
    # Allows answering "has anyone texted you?" across chats; false restricts direct-chat memories to that same chat
    share_across_chats: bool = True
    followups: bool = True  # Remind the character to casually check in on scheduled/upcoming events when due
    # Semantic memory search using a local CPU-only embedding model; falls back to lexical matching if model files are missing
    semantic: bool = True
    embed_model_dir: str = "data/models/bge-small-en-v1.5"
    max_items_per_batch: int = 6  # Max memories extracted per consolidation batch
    recall_max_items: int = 6  # Max memories included in a single reply
    recall_max_chars: int = 1500  # Total character budget for memories included in a single reply
    half_life_days: float = 14.0  # Decay rate for ordinary memories; higher importance decays slower and key facts never fade


class LifeConfig(BaseModel):
    """Daily rhythm: sleep schedule, good morning/night, and proactive outreach. Requires emotion.mode != "off"."""

    enabled: bool = False
    bedtime_earliest: str = "22:30"  # Pick a random bedtime each day within this window
    bedtime_latest: str = "01:00"
    sleep_hours_min: float = 8.0
    sleep_hours_max: float = 9.0
    wake_messages: int = 3  # Messages from the owner within wake_window_s seconds needed to wake the character while asleep
    wake_window_s: float = 120.0
    back_to_sleep_s: float = 300.0  # Go back to sleep if no new messages arrive for this long after waking up
    # Stay awake for the day if woken this close to normal wake-up time
    wake_early_s: float = 5400.0
    goodnight_chance: float = Field(default=0.75, ge=0, le=1)  # Probability of saying good night to the owner before bed
    morning_chance: float = Field(default=0.6, ge=0, le=1)  # Probability of saying good morning to the owner upon waking
    proactive: bool = True  # Proactive outreach
    proactive_targets: list[str] = Field(default_factory=list)  # Additional user IDs besides the owner that the character may message proactively
    # Extra urge score boost for listed contacts (threshold 0.40), lifting unfamiliar contacts from -0.1..0.15 so it reaches out after a few quiet hours
    proactive_target_boost: float = Field(default=0.4, ge=0, le=1)
    proactive_max_per_day: int = 4  # Max proactive outreaches per day across all contacts (excluding good morning/night)
    proactive_check_minutes: float = 10.0  # Interval between proactive outreach evaluations (no model call)
    # Idle web browsing (requires web.enabled); each session uses two model calls and one search
    browse: bool = True
    browse_per_day: int = Field(default=3, ge=0)  # Max actual browsing sessions per day
    browse_gap_hours: float = Field(default=2.5, ge=0)  # Minimum interval between browsing sessions
    # Browsing takes time: results only become known after browse_read_minutes have elapsed
    browse_takes_time: bool = False
    browse_read_minutes: list[float] = Field(default_factory=lambda: [15.0, 35.0])
    # Casually share browsed items (videos/webpages) when proactively messaging the owner
    # Minimum hours between shares and daily cap (0 = unlimited); explicit user requests for videos bypass these limits
    share_min_gap_h: float = 8.0
    share_max_per_day: int = 1
    browse_idle_minutes: float = Field(default=20.0, ge=0)  # Idle duration after a chat ends before the character counts as free
    daily_plan: bool = True  # Daily life: a persistent lifestyle baseline plus a generated daily schedule (one model call per day)
    profile_file: str = "data/life/profile.md"  # Lifestyle baseline file; generated on first run and editable by hand
    # Personality growth: proposes up to 3 preference/opinion shifts per day, taking effect only after the owner approves via scripts/growth.py
    growth: bool = False
    # Diary: decide once per night after diary_hour; diary_chance is the base probability of writing
    diary: bool = True
    diary_hour: int = 21
    diary_chance: float = 0.45
    growth_file: str = "data/life/growth.json"

    @field_validator("proactive_targets", mode="before")
    @classmethod
    def _targets(cls, v):
        return [str(x) for x in (v or [])]


class LoggingConfig(BaseModel):
    dir: str = "data/logs"
    level: str = "INFO"
    keep_days: int = 14


class McpServerConfig(BaseModel):
    url: str = ""  # MCP server URL (Streamable HTTP); empty disables connection
    url_env: str = ""  # Env var name holding the URL when it contains a secret (takes precedence over url)

    def resolved_url(self) -> str:
        return read_secret(self.url_env) if self.url_env else self.url
    token_env: str = ""  # Env var name holding the auth token (leave empty if unused; never put the token directly here)
    allow: list[str] = Field(default_factory=list)  # Allowed tools (read-only query tools only)
    timeout_s: float = 20.0
    proxy: str = ""  # Optional proxy URL, e.g. http://127.0.0.1:8080; empty connects directly


class ToolsConfig(BaseModel):
    """MCP lookup helper for the owner. Only triggered in direct chat with the owner, exposing read-only query tools."""

    enabled: bool = False
    # Keywords in direct chat with the owner that gate lookup consideration (first-pass filter without calling the model)
    trigger: str = (r"(?i)\b(?:server|vps|load|traffic|disk|nginx|mysql|database|logs?|connections?|connected|online|ports?|uptime|ip|ips)\b|\bwho(?:'s| is) (?:on|connected)\b|\b(?:is|went) down\b")
    mcp: dict[str, McpServerConfig] = Field(default_factory=dict)


class WebConfig(BaseModel):
    """Web search and browsing (via a no-account search engine). Open to everyone with no usage limit."""

    enabled: bool = False
    timeout_s: float = 12.0
    fallback_proxy: str = ""  # Fallback proxy URL if direct connection fails, e.g. http://127.0.0.1:8080; empty disables proxy
    results: int = Field(default=5, ge=1, le=10)  # Number of results per search
    page_chars: int = Field(default=4000, ge=200)  # Maximum characters to extract from a web page
    # Env var name for the Tavily API key (preferred when set; falls back to web search engines when exhausted)
    tavily_key_env: str = "TAVILY_API_KEY"


class WorkConfig(BaseModel):
    """Work tasks: create slides or documents on request and send them back.

    Files stay inside workspace; the owner has no limit, while others get normal_per_day normal tier
    and full_per_day full tier tasks per day. Declines when over quota or busy; completing tasks drains energy."""

    enabled: bool = False
    # Independent toggle for reading incoming files even when work tasks are disabled
    read_files: bool = True
    workspace: str = "data/workspace"  # All file creation, reads, and deletions are confined to this directory
    normal_per_day: int = 3  # Normal tier: counts only file/image generation tasks, not regular Q&A
    full_per_day: int = 1  # Full tier: used only when explicitly asked to go all out or do a thorough job
    normal_effort: float = 0.03  # Energy cost per normal tier task (max energy is 1.0)
    full_effort: float = 0.06  # Energy cost per full tier task
    busy_energy: float = 0.2  # Minimum energy required; below this threshold the character is too tired to take tasks
    drop_after_hours: float = 20.0  # Expiration window for accepted tasks if still busy (the character notifies the requester)
    max_attempts: int = 3  # Maximum retry attempts on task failure
    # Incoming file limits: allowed extensions and max size; content is read only and never executed
    file_types: list[str] = Field(default_factory=lambda: [  # Includes code, web, config, log, and subtitle formats
        ".txt", ".md", ".csv", ".json", ".docx", ".pptx", ".xlsx", ".pdf", ".log", ".py", ".js", ".ts", ".java", ".c",
        ".cpp", ".h", ".cs", ".go", ".rs", ".html", ".htm", ".css", ".xml", ".yaml", ".yml", ".ini", ".toml", ".sql",
        ".sh", ".bat", ".ps1", ".srt", ".lrc", ".tex", ".rtf"])
    file_max_mb: float = 20.0
    file_read_chars: int = 20000  # Max characters extracted per file for work tasks
    file_note_chars: int = 900  # Max leading characters of a file shown to the character in regular chat
    # Image generation
    image_per_day: int = 5
    image_model: str = ""  # Name of the image generation model at IMAGE_BASE_URL; empty = no pictures
    image_size: str = "1024x1024"  # Fallback size when aspect-specific dimensions are unset or large generation fails
    # Image dimensions by aspect ratio (portrait/landscape/square) chosen in the prompt
    image_sizes: dict[str, str] = Field(default_factory=lambda: {"portrait": "1536x2048", "landscape": "2048x1536", "square": "2048x2048"})
    image_base_env: str = "IMAGE_BASE_URL"  # Env var names for the image generation API URL and key
    image_key_env: str = "IMAGE_API_KEY"
    image_price: float = 0.1  # Unit cost per generated image for cost tracking
    # Spontaneous drawings for the owner (e.g., sketching a flower mentioned in chat; owner-only,
    # excluded from the daily quota) with a conservative cap to prevent excessive generation
    share_draw_chance: float = 0.3
    share_draw_per_day: int = 2


class Settings(BaseModel):
    timezone: str = "UTC"
    database_url: str = "sqlite+aiosqlite:///data/aichar.db"
    persona_file: str = "config/persona.yaml"
    # Owner IDs per platform, e.g. {console: "console-user"}, used to identify the owner
    owner_ids: dict[str, str] = Field(default_factory=dict)
    transport: TransportConfig = Field(default_factory=TransportConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    emotion: EmotionConfig = Field(default_factory=EmotionConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    life: LifeConfig = Field(default_factory=LifeConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    work: WorkConfig = Field(default_factory=WorkConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_settings(path: str | Path = "config/settings.yaml", env_file: str | Path | None = ".env") -> Settings:
    if env_file and Path(env_file).exists():
        load_dotenv(env_file, override=False)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Settings file {p} not found. Copy config/settings.example.yaml and edit it.")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return Settings.model_validate(raw)


def read_secret(env_name: str) -> str:
    """Read a secret by environment variable name; returns an empty string if unset."""
    return os.environ.get(env_name, "") if env_name else ""
