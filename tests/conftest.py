import os
import sys
from pathlib import Path

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "test-token")
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_USER", "groom")
os.environ.setdefault("POSTGRES_DB", "groom_bot")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "55432")
os.environ.setdefault("HISTORY_WINDOW", "5")
os.environ.setdefault("SUMMARIZE_AFTER", "10")
os.environ.setdefault("MAX_MESSAGE_CHARS", "2000")
os.environ.setdefault("RATE_LIMIT_PER_MIN", "3")
os.environ.setdefault("RATE_LIMIT_PER_DAY", "10")
os.environ.setdefault("PROACTIVE_ENABLED", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import db


@pytest.fixture(scope="session", autouse=True)
async def _db_pool():
    await db.init()
    yield
    await db.close()


@pytest.fixture(autouse=True)
async def _wipe_tables(_db_pool):
    async with db.pool().acquire() as conn:
        await conn.execute("TRUNCATE users, messages, rate_events RESTART IDENTITY CASCADE")
    yield
