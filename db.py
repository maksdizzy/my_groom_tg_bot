from __future__ import annotations

import json
from datetime import datetime

import asyncpg

import config

_pool: asyncpg.Pool | None = None


_MIGRATIONS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS summary_at_msg_id BIGINT NOT NULL DEFAULT 0",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS facts_json TEXT NOT NULL DEFAULT '{}'",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS timezone TEXT",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS tz_asked_at TIMESTAMPTZ",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS next_proactive_at TIMESTAMPTZ",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS next_proactive_kind TEXT",
    "CREATE INDEX IF NOT EXISTS idx_users_next_proactive "
    "ON users (next_proactive_at) WHERE next_proactive_at IS NOT NULL",
    f"""
    CREATE TABLE IF NOT EXISTS message_embeddings (
        chunk_id     BIGSERIAL PRIMARY KEY,
        user_id      BIGINT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        first_msg_id BIGINT NOT NULL,
        last_msg_id  BIGINT NOT NULL,
        chunk_text   TEXT   NOT NULL,
        embedding    VECTOR({config.EMBEDDING_DIMS}) NOT NULL,
        created_at   TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_embeddings_user ON message_embeddings (user_id)",
    "CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw "
    "ON message_embeddings USING hnsw (embedding vector_cosine_ops)",
)


async def apply_runtime_migrations() -> None:
    async with pool().acquire() as conn:
        for sql in _MIGRATIONS:
            await conn.execute(sql)


async def init() -> None:
    global _pool
    _pool = await asyncpg.create_pool(
        dsn=config.DSN,
        min_size=1,
        max_size=10,
        command_timeout=30,
    )
    await apply_runtime_migrations()


async def close() -> None:
    if _pool is not None:
        await _pool.close()


def pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("DB pool not initialized")
    return _pool


# ---------------- Users ----------------

async def ensure_user(user_id: int, username: str | None, first_name: str | None) -> dict:
    async with pool().acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO users (user_id, tg_username, first_name)
            VALUES ($1, $2, $3)
            ON CONFLICT (user_id) DO UPDATE
                SET tg_username = EXCLUDED.tg_username,
                    first_name  = EXCLUDED.first_name
            RETURNING user_id, is_banned, summary, timezone, next_proactive_at
            """,
            user_id,
            username,
            first_name,
        )
        return dict(row)


async def is_banned(user_id: int) -> bool:
    async with pool().acquire() as conn:
        row = await conn.fetchrow("SELECT is_banned FROM users WHERE user_id = $1", user_id)
        return bool(row and row["is_banned"])


async def get_profile(user_id: int) -> dict:
    async with pool().acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT first_name, tg_username, summary, facts_json, summary_at_msg_id,
                   timezone, tz_asked_at
            FROM users WHERE user_id = $1
            """,
            user_id,
        )
        if not row:
            return {
                "first_name": None, "tg_username": None,
                "summary": "", "facts_json": "{}", "summary_at_msg_id": 0,
                "timezone": None, "tz_asked_at": None,
            }
        return dict(row)


async def get_facts(user_id: int) -> dict:
    async with pool().acquire() as conn:
        val = await conn.fetchval("SELECT facts_json FROM users WHERE user_id = $1", user_id)
    if not val:
        return {}
    try:
        parsed = json.loads(val)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


# ---------------- Proactive scheduling ----------------

async def set_timezone(user_id: int, tz: str) -> None:
    async with pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET timezone = $1 WHERE user_id = $2", tz, user_id
        )


async def clear_timezone(user_id: int) -> None:
    async with pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET timezone = NULL, next_proactive_at = NULL, "
            "next_proactive_kind = NULL WHERE user_id = $1",
            user_id,
        )


async def mark_tz_asked(user_id: int) -> None:
    async with pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET tz_asked_at = NOW() WHERE user_id = $1", user_id
        )


async def set_next_proactive(user_id: int, at: datetime | None, kind: str | None) -> None:
    async with pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET next_proactive_at = $1, next_proactive_kind = $2 "
            "WHERE user_id = $3",
            at, kind, user_id,
        )


async def due_proactive_users() -> list[dict]:
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT user_id, timezone, next_proactive_at, next_proactive_kind
            FROM users
            WHERE next_proactive_at IS NOT NULL
              AND next_proactive_at <= NOW()
              AND is_banned = FALSE
              AND timezone IS NOT NULL
            """
        )
        return [dict(r) for r in rows]


async def unscheduled_users_with_timezone() -> list[dict]:
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT user_id, timezone
            FROM users
            WHERE timezone IS NOT NULL
              AND next_proactive_at IS NULL
              AND is_banned = FALSE
            """
        )
        return [dict(r) for r in rows]


async def last_user_message_at(user_id: int) -> datetime | None:
    async with pool().acquire() as conn:
        return await conn.fetchval(
            "SELECT MAX(created_at) FROM messages WHERE user_id = $1 AND role = 'user'",
            user_id,
        )


# ---------------- Messages ----------------

async def add_message(user_id: int, role: str, content: str) -> int:
    async with pool().acquire() as conn:
        msg_id = await conn.fetchval(
            "INSERT INTO messages (user_id, role, content) VALUES ($1, $2, $3) RETURNING id",
            user_id,
            role,
            content,
        )
        return int(msg_id)


async def recent_messages(user_id: int, limit: int) -> list[dict]:
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, role, content
            FROM messages
            WHERE user_id = $1
            ORDER BY created_at DESC
            LIMIT $2
            """,
            user_id,
            limit,
        )
        return [dict(r) for r in reversed(rows)]


async def count_messages(user_id: int) -> int:
    async with pool().acquire() as conn:
        val = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE user_id = $1 AND role <> 'system'",
            user_id,
        )
        return int(val or 0)


async def unsummarized_messages(user_id: int, exclude_recent: int) -> list[dict]:
    """Messages newer than summary_at_msg_id and outside the recent window."""
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            WITH recent AS (
                SELECT id FROM messages
                WHERE user_id = $1
                ORDER BY created_at DESC
                LIMIT $2
            ),
            cutoff AS (
                SELECT COALESCE(summary_at_msg_id, 0) AS last_id
                FROM users WHERE user_id = $1
            )
            SELECT id, role, content
            FROM messages
            WHERE user_id = $1
              AND id > (SELECT last_id FROM cutoff)
              AND id NOT IN (SELECT id FROM recent)
            ORDER BY created_at ASC
            """,
            user_id,
            exclude_recent,
        )
        return [dict(r) for r in rows]


# ---------------- Summary & facts ----------------

async def mark_summarized(
    user_id: int,
    last_msg_id: int,
    new_summary: str,
    new_facts_json: str,
) -> None:
    async with pool().acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                UPDATE users
                SET summary = $1,
                    summary_at_msg_id = GREATEST(summary_at_msg_id, $2),
                    facts_json = $3
                WHERE user_id = $4
                """,
                new_summary,
                last_msg_id,
                new_facts_json,
                user_id,
            )


async def set_summary(user_id: int, summary: str) -> None:
    async with pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET summary = $1 WHERE user_id = $2",
            summary,
            user_id,
        )


async def get_summary(user_id: int) -> str:
    async with pool().acquire() as conn:
        val = await conn.fetchval("SELECT summary FROM users WHERE user_id = $1", user_id)
        return val or ""


# ---------------- Embeddings / retrieval ----------------

def _vec_literal(vec: list[float]) -> str:
    """Render a Python list of floats as pgvector text literal: '[0.1, 0.2, ...]'."""
    return "[" + ",".join(f"{x:.7f}" for x in vec) + "]"


async def save_embedding_chunk(
    user_id: int,
    first_msg_id: int,
    last_msg_id: int,
    chunk_text: str,
    embedding: list[float],
) -> int:
    async with pool().acquire() as conn:
        chunk_id = await conn.fetchval(
            """
            INSERT INTO message_embeddings
                (user_id, first_msg_id, last_msg_id, chunk_text, embedding)
            VALUES ($1, $2, $3, $4, $5::vector)
            RETURNING chunk_id
            """,
            user_id,
            first_msg_id,
            last_msg_id,
            chunk_text,
            _vec_literal(embedding),
        )
        return int(chunk_id)


async def search_similar(
    user_id: int,
    embedding: list[float],
    top_k: int,
    min_similarity: float,
    exclude_msg_ids: set[int] | list[int] | None = None,
) -> list[dict]:
    """Cosine similarity search via pgvector. Returns chunks with similarity >= min_similarity.

    similarity = 1 - cosine_distance; pgvector's <=> is cosine distance.
    """
    exclude = list(exclude_msg_ids or [])
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT chunk_id, first_msg_id, last_msg_id, chunk_text,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM message_embeddings
            WHERE user_id = $2
              AND (cardinality($3::bigint[]) = 0
                   OR (first_msg_id != ALL($3) AND last_msg_id != ALL($3)))
            ORDER BY embedding <=> $1::vector ASC
            LIMIT $4
            """,
            _vec_literal(embedding),
            user_id,
            exclude,
            top_k,
        )
        return [dict(r) for r in rows if float(r["similarity"]) >= min_similarity]


# ---------------- Reset ----------------

async def reset_user(user_id: int) -> None:
    async with pool().acquire() as conn:
        async with conn.transaction():
            await conn.execute("DELETE FROM messages WHERE user_id = $1", user_id)
            await conn.execute("DELETE FROM message_embeddings WHERE user_id = $1", user_id)
            await conn.execute(
                "UPDATE users SET summary = '', summary_at_msg_id = 0, facts_json = '{}' "
                "WHERE user_id = $1",
                user_id,
            )


# ---------------- Rate limiting ----------------

async def log_rate_event(user_id: int) -> None:
    async with pool().acquire() as conn:
        await conn.execute("INSERT INTO rate_events (user_id) VALUES ($1)", user_id)


async def rate_counts(user_id: int) -> tuple[int, int]:
    async with pool().acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT
                COUNT(*) FILTER (WHERE created_at > NOW() - INTERVAL '1 minute') AS per_min,
                COUNT(*) FILTER (WHERE created_at > NOW() - INTERVAL '1 day')    AS per_day
            FROM rate_events
            WHERE user_id = $1
            """,
            user_id,
        )
        return int(row["per_min"] or 0), int(row["per_day"] or 0)


async def prune_rate_events() -> None:
    async with pool().acquire() as conn:
        await conn.execute(
            "DELETE FROM rate_events WHERE created_at < NOW() - INTERVAL '2 days'"
        )
