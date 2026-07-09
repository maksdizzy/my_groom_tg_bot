# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Stack at a glance

Telegram bot (aiogram 3) → OpenRouter (chat + embeddings) → PostgreSQL with `pgvector`. All deployed via `docker compose`, long-polling — no inbound ports.

## Common commands

```bash
# Local dev loop — needs a pgvector instance on localhost:55432 with init.sql applied
docker run -d --name groom-pg-test \
  -e POSTGRES_USER=groom -e POSTGRES_PASSWORD=test -e POSTGRES_DB=groom_bot \
  -p 55432:5432 \
  -v "$PWD/init.sql:/docker-entrypoint-initdb.d/init.sql:ro" \
  pgvector/pgvector:pg16

# Tests (pytest, asyncio session-scoped loop)
.venv/bin/python -m pytest                          # full suite (~5s)
.venv/bin/python -m pytest tests/test_bot_flow.py   # one file
.venv/bin/python -m pytest -k retrieval -v          # by name

# Lint
.venv/bin/ruff check --select F,E,W,B,UP --ignore E501 .

# Live deploy
docker compose up -d --build      # IMPORTANT: --build is required after code changes,
                                  # `docker compose restart` only bounces the container
                                  # and keeps the OLD image
docker compose logs -f bot
docker compose logs -f bot 2>&1 | grep -iE "retriev|summar"   # observe memory layers
docker compose logs -f bot 2>&1 | grep -iE "proactive|timezone"  # observe proactive scheduler

# Backfill embeddings for messages that predate the pgvector feature (idempotent)
CONTAINER=$(docker compose ps -q bot)
docker exec "$CONTAINER" python /app/scripts/backfill_embeddings.py
```

## Architecture: the 4-layer memory model

This is the central design and is not obvious from any single file. On every incoming message, [memory.py](memory.py) `build_messages` assembles the system prompt from these layers, in order:

1. **`prompt.md`** — voice/style rules. Read at startup into `config.SYSTEM_PROMPT`. Currently rules 13–16 specifically guard against model failure modes the live bot exhibited (denying memory, using markdown, em-dashes).
2. **Identity block** — `first_name` + `@username` from the `users` row. Without this the model refuses to use the user's name.
3. **`users.facts_json`** — JSON dict of structured facts (`name`, `work`, `family`, `pets`, `preferences`, …). The LLM itself maintains this in [llm.py](llm.py) `summarize_and_extract`.
4. **`users.summary`** — narrative summary, capped at `SUMMARY_MAX_CHARS`. Updated incrementally (see below).
5. **Retrieval block** — top-K chunks from `message_embeddings` with cosine similarity ≥ `RETRIEVAL_MIN_SIMILARITY`, excluding chunks whose msg_ids overlap with the current history window. Logged as `INFO memory :: retrieval user=...: N chunk(s)`.

Then the last `HISTORY_WINDOW` rows from `messages` (verbatim) and finally the new user message.

After each successful reply, [bot.py](bot.py) `on_text` fires up to three independent background tasks:
- `_summarize_then_apply_tz` → `memory.maybe_summarize_and_extract` — gates on `total > SUMMARIZE_AFTER` AND `unsummarized_count >= SUMMARIZE_EVERY`, calls LLM with JSON output (`{summary, facts, timezone?}`), atomically updates `users.summary`, `users.facts_json`, and `users.summary_at_msg_id`; a returned timezone is applied via `proactive.apply_timezone`.
- `memory.embed_last_pair` — embeds the `(user, assistant)` pair via OpenRouter, writes a chunk to `message_embeddings`.
- `proactive.maybe_extract_timezone` — only while `users.timezone IS NULL`: runs `llm.extract_timezone` over the last 8 messages, validates via `tzutil.parse_timezone`, stores and arms the first slot.

**Why the layers don't compete:** raw window gives exact recent phrasing; summary captures themes; facts give deterministic personal data (name/work/cat); retrieval surfaces specific old details that summarization compressed away.

## Proactive messages (bot writes first)

[proactive.py](proactive.py) + [tzutil.py](tzutil.py). Every `PROACTIVE_TICK_SECONDS` a background loop in [bot.py](bot.py) `_periodic_proactive` calls `proactive.run_pass(bot)`: selects users with `next_proactive_at <= NOW()`, generates an LLM greeting via `memory.build_proactive_messages` (shared layers + history + trailing system instruction, **no retrieval** — nothing to embed), sends via `bot.send_message(chat_id=user_id)`, stores the sanitized reply as an assistant row, reschedules.

Non-obvious rules encoded there:
- **Send-then-store** (opposite of `on_text`): a `TelegramForbiddenError` must not leave a phantom assistant row. Forbidden clears the slot; it re-arms in `on_text` when the user comes back.
- **Slot math lives in `tzutil.compute_next_slot`** (pure, injectable `random.Random`): after morning → evening today with `PROACTIVE_EVENING_PROBABILITY`, else next morning (never today's morning again — double-send guard); after evening → next morning (today's, if handled past midnight).
- **Lateness cap** `PROACTIVE_MAX_LATE_MINUTES` (90): slots missed while the bot was down are silently rescheduled — no "доброе утро" at 17:00. LLM failures keep the slot (retried next tick, bounded by the same cap).
- **Skip-if-active**: a `role='user'` message within `PROACTIVE_SKIP_ACTIVE_MINUTES` (120) skips the send, only reschedules.
- **Timezone acquisition is in-character**: while `users.timezone IS NULL`, `memory.build_messages` appends a **trailing** system instruction (after the user turn — buried-in-system-prompt placement was silently ignored by the model in production) to weave in a question about her local time/city (throttled via `users.tz_asked_at`, re-asks every day — `memory.TZ_REASK_DAYS`). `users.timezone` stores an IANA name or a `+HH:MM` offset; `tzutil.parse_timezone` validates all LLM output before storage. prompt.md rule 17 forbids the model from claiming it "can't write first" (observed failure mode).
- **No timezone → no proactive messages.** `/reset` intentionally preserves timezone/slot (operational metadata, not conversation memory).
- **Import direction**: `tzutil` ← (`memory`, `proactive`); `proactive` → `memory`; `memory` must NOT import `proactive` (cycle) — that's why `bot._summarize_then_apply_tz` does the chaining.

## Important non-obvious things

- **Incremental summarization is `O(1)` per message, not `O(n)`.** `unsummarized_messages` in [db.py](db.py) uses `users.summary_at_msg_id` as a cutoff so the summarizer never re-reads old history. If you change this, you re-introduce linear cost growth on long sessions.

- **`sanitize_reply` lives in [sanitize.py](sanitize.py)** (bot.py and proactive.py both import it): strips `**bold**`, `__italic__`, and replaces `—`/`–` with `-` *before* writing to `messages` and *before* sending. So `messages` stores already-clean text, and embeddings are built from clean text. Telegram is sent plain-text on purpose — MarkdownV2 has too many escape pitfalls.

- **Embeddings: bge-m3, 1024 dims.** Default `EMBEDDING_MODEL=baai/bge-m3`. We tested `qwen/qwen3-embedding-8b` — it returns **4096 dims** (Explore agent doc was wrong) which exceeds pgvector's HNSW limit of 2000. Stick with 1024-dim multilingual models.

- **Backfill is manual, not automatic.** `db.init` only runs idempotent ALTER/CREATE migrations, not embedding generation. Pre-existing message rows have no chunks until [scripts/backfill_embeddings.py](scripts/backfill_embeddings.py) is run. The script is idempotent (checks `(first_msg_id, last_msg_id)` against existing chunks).

- **`docker compose restart` does NOT rebuild.** Code changes only ship via `docker compose up -d --build`. This caught us once — retrieval logging was in source but not in the running container.

- **Test event-loop scope is `session`.** [pytest.ini](pytest.ini) sets `asyncio_default_fixture_loop_scope = session` and `asyncio_default_test_loop_scope = session`. asyncpg's pool is created once in [tests/conftest.py](tests/conftest.py) and reused across all tests; tables are truncated between tests via the `_wipe_tables` autouse fixture. If you switch to per-function loops, asyncpg will crash with `another operation is in progress`.

- **Tests need a real pgvector** on `localhost:55432` (see commands above). `test_db_integration.py` and `test_bot_flow.py` exercise actual pgvector queries — there are no DB mocks because mocking SQL would defeat the integration value.

- **OpenRouter API surface for embeddings is OpenAI-compatible.** Same `AsyncOpenAI` client is used in both [llm.py](llm.py) and [embeddings.py](embeddings.py), pointed at `https://openrouter.ai/api/v1`. No special SDK needed.

## DB schema essentials

- `users` — one row per Telegram user. Per-user state lives here: `summary`, `facts_json`, `summary_at_msg_id`, `is_banned`, plus proactive fields: `timezone`, `tz_asked_at`, `next_proactive_at`, `next_proactive_kind`. Schema changes go to **both** [init.sql](init.sql) (fresh volumes) and `db.py::_MIGRATIONS` (running installs).
- `messages` — append-only log, never pruned, FK cascades to embeddings on user delete.
- `message_embeddings` — chunk = one `(user, assistant)` pair, 1024-dim vector, HNSW index on cosine.
- `rate_events` — pruned every hour by a background task in [bot.py](bot.py) `_periodic_prune`.

All `users`/`messages`/`embeddings` queries are parameterized by `user_id`. Cross-user data leakage is not possible by construction; multiple integration tests assert isolation.

## Environment variables

Everything required is documented in [.env.example](.env.example). Notable knobs:
- `HISTORY_WINDOW` (20) — rows passed verbatim
- `SUMMARIZE_AFTER` (30) — total msgs that unlock summarization
- `SUMMARIZE_EVERY` (10) — re-summarize every N new messages past the threshold
- `RETRIEVAL_MIN_SIMILARITY` (0.55) — lower → more recall, more noise
- `PROACTIVE_ENABLED` (1) — kill switch for bot-initiated messages
- `PROACTIVE_MORNING_START/END` (8/11), `PROACTIVE_EVENING_START/END` (20/23) — local-time send windows
- `PROACTIVE_EVENING_PROBABILITY` (0.5) — chance of an evening message after a morning one
- `PROACTIVE_SKIP_ACTIVE_MINUTES` (120), `PROACTIVE_MAX_LATE_MINUTES` (90), `PROACTIVE_TICK_SECONDS` (300)

The system prompt is loaded from [prompt.md](prompt.md) **at startup only** — changes to that file require `docker compose restart bot`.
