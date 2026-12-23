# aichar

[![Tests](https://github.com/kyshanshi/aichar/actions/workflows/tests.yml/badge.svg)](https://github.com/kyshanshi/aichar/actions/workflows/tests.yml)

A long-running AI character with its own daily routine, emotions and memory. It gets sleepy and tired, remembers what you told it last week, and sometimes messages you first. You chat with it in your terminal, so no messaging account is needed.

Who the character is, how it talks and what it calls you all live in one persona file. Swap the file and you get a different person. The bundled example character, Finn, is fictional.

## Features

- **Chats like a person texting**: waits for you to finish, splits long replies into several messages, and simulates typing and "didn't see it right away" delays.
- **Long-term memory**: distils conversations into memories and recalls them by topic and meaning. Memories are updated when facts change and fade with time.
- **Emotions and relationships**: mood, energy and social battery change over time, and it talks differently to people it knows well. The emotion engine uses only the standard library and never calls a model.
- **Daily life**: plans its day, sleeps, can be woken for something urgent, says good morning and good night, and starts conversations.
- **Checks before sending**: works out what you mean before replying, then reviews the draft for repetition, made-up facts and customer-service tone.
- **Impersonation defence**: spots fake system notices and "your owner said it's fine", so other people's messages are never treated as commands.
- **Web and file work (optional)**: searches and reads web pages, makes PowerPoint files, Word files and drawings and tells you where they are saved, and queries server status read-only through MCP.

## Quick start

You need Python 3.12 or later and a key for an OpenAI-compatible model API (any service that offers `/chat/completions`).

```bash
git clone https://github.com/kyshanshi/aichar.git
cd aichar
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev,work]"

cp config/settings.example.yaml config/settings.yaml
cp config/persona.example.yaml config/persona.yaml
cp .env.example .env
```

Put your key into `.env` as `LLM_API_KEY`. In `config/settings.yaml`, set `base_url`, the names of your models (`your-chat-model` and `your-small-model`) and your `timezone`. Then start it:

```bash
.venv/bin/python -m aichar
```

It starts in terminal mode: type to chat, `/quit` to exit. The first message after a pause sometimes takes up to two minutes to be answered. That is on purpose; set `conversation.slow_start_chance: 0` to switch it off. On Windows, use `.\.venv\Scripts\python.exe` and `copy`.

The first start makes a few extra model calls to create the character's background and plan for the day. It also keeps a sleep schedule (in the time zone from `settings.yaml`, UTC by default), so it may not answer late at night. Set `life.enabled` to `false` to turn that off.

### Recall by meaning (optional)

Install `.[semantic]`, then download `onnx/model.onnx` and `tokenizer.json` from [Xenova/bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5) into `data/models/bge-small-en-v1.5/`. Without it, memories are matched by wording only.

### Connect another platform (optional)

The terminal is the only built-in transport, and it is a one-to-one chat. To use another messaging platform, implement the `Transport` interface in `src/aichar/transport/base.py`, then register it in `TransportConfig` (`core/config.py`) and `build_transport` (`app.py`).

Group chat, looking at images, reading files people send, and taking back messages are already in the core. They only work on a platform that supports them, not in the terminal.

## Make it your own

- `config/persona.yaml`: name, identity, personality, speaking style and what it calls its owner. It is read-only at runtime, so chats cannot change it.
- `config/settings.yaml`: models, routine, group permissions and feature switches, all commented.
- `config/reply_rules.example.md`: the draft-review rules, one per line. Edits apply from the next reply.

Prompts use `$ME`, `$OWNER` and `$WHO` for the character's name, what it calls its owner, and who it is. They are filled in just before each model call (see `src/aichar/core/terms.py`).

## Layout

```
src/aichar/
  app.py            wires everything together
  transport/        interface and terminal implementation
  conversation/     reply pipeline: batching, think-first, review, commands, guards
  character/        persona and prompts
  emotion/          emotion engine
  memory/           long-term memory
  life/             routine, daily plan, diary, growth
  web/  work/  tools/   browsing, files and drawing, MCP queries
  llm_router/       picks a model per task, with fallbacks
  storage/          SQLite storage
migrations/         database migrations
tests/              tests with fake models, no network
scripts/            small tools to inspect memories, mood and reply logs
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Privacy

Chat history, memories and logs stay in `data/` on your machine, which `.gitignore` excludes. Messages are sent to the model provider you configure. If you turn on web browsing, search terms go to the search service and the pages it opens.

Note: with the default prompts, the character denies being an AI. Tell people it is an AI before you let them chat with it.

## License

[MIT](LICENSE)
