CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    user_id             BIGINT PRIMARY KEY,
    tg_username         TEXT,
    first_name          TEXT,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    is_banned           BOOLEAN     DEFAULT FALSE,
    summary             TEXT        DEFAULT '',
    summary_at_msg_id   BIGINT      NOT NULL DEFAULT 0,
    facts_json          TEXT        NOT NULL DEFAULT '{}',
    timezone            TEXT,
    tz_asked_at         TIMESTAMPTZ,
    next_proactive_at   TIMESTAMPTZ,
    next_proactive_kind TEXT
);

-- Idempotent migrations for pre-existing installations
ALTER TABLE users ADD COLUMN IF NOT EXISTS summary_at_msg_id   BIGINT NOT NULL DEFAULT 0;
ALTER TABLE users ADD COLUMN IF NOT EXISTS facts_json          TEXT   NOT NULL DEFAULT '{}';
ALTER TABLE users ADD COLUMN IF NOT EXISTS timezone            TEXT;
ALTER TABLE users ADD COLUMN IF NOT EXISTS tz_asked_at         TIMESTAMPTZ;
ALTER TABLE users ADD COLUMN IF NOT EXISTS next_proactive_at   TIMESTAMPTZ;
ALTER TABLE users ADD COLUMN IF NOT EXISTS next_proactive_kind TEXT;

CREATE INDEX IF NOT EXISTS idx_users_next_proactive
    ON users (next_proactive_at) WHERE next_proactive_at IS NOT NULL;

CREATE TABLE IF NOT EXISTS messages (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    role       TEXT   NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content    TEXT   NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_user_created
    ON messages (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS rate_events (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rate_events_user_created
    ON rate_events (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS message_embeddings (
    chunk_id     BIGSERIAL PRIMARY KEY,
    user_id      BIGINT       NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    first_msg_id BIGINT       NOT NULL,
    last_msg_id  BIGINT       NOT NULL,
    chunk_text   TEXT         NOT NULL,
    embedding    VECTOR(1024) NOT NULL,
    created_at   TIMESTAMPTZ  DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_embeddings_user
    ON message_embeddings (user_id);

CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
    ON message_embeddings USING hnsw (embedding vector_cosine_ops);
