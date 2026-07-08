import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _req(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Missing required env var: {name}")
    return val


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


TELEGRAM_BOT_TOKEN = _req("TELEGRAM_BOT_TOKEN")

OPENROUTER_API_KEY = _req("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-haiku-4-5")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "baai/bge-m3")
EMBEDDING_DIMS = _int("EMBEDDING_DIMS", 1024)

POSTGRES_USER = os.getenv("POSTGRES_USER", "groom")
POSTGRES_PASSWORD = _req("POSTGRES_PASSWORD")
POSTGRES_DB = os.getenv("POSTGRES_DB", "groom_bot")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "db")
POSTGRES_PORT = _int("POSTGRES_PORT", 5432)

DSN = (
    f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
    f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
)

HISTORY_WINDOW = _int("HISTORY_WINDOW", 20)
SUMMARIZE_AFTER = _int("SUMMARIZE_AFTER", 30)
SUMMARIZE_EVERY = _int("SUMMARIZE_EVERY", 10)
MAX_MESSAGE_CHARS = _int("MAX_MESSAGE_CHARS", 2000)
RATE_LIMIT_PER_MIN = _int("RATE_LIMIT_PER_MIN", 15)
RATE_LIMIT_PER_DAY = _int("RATE_LIMIT_PER_DAY", 300)
RETRIEVAL_TOP_K = _int("RETRIEVAL_TOP_K", 3)
RETRIEVAL_MIN_SIMILARITY = float(os.getenv("RETRIEVAL_MIN_SIMILARITY", "0.55"))
SUMMARY_MAX_CHARS = _int("SUMMARY_MAX_CHARS", 1500)
FACTS_MAX_CHARS = _int("FACTS_MAX_CHARS", 1500)

# Proactive messages (bot writes first)
PROACTIVE_ENABLED = _int("PROACTIVE_ENABLED", 1) == 1
PROACTIVE_MORNING_START = _int("PROACTIVE_MORNING_START", 8)
PROACTIVE_MORNING_END = _int("PROACTIVE_MORNING_END", 11)
PROACTIVE_EVENING_START = _int("PROACTIVE_EVENING_START", 20)
PROACTIVE_EVENING_END = _int("PROACTIVE_EVENING_END", 23)
PROACTIVE_EVENING_PROBABILITY = float(os.getenv("PROACTIVE_EVENING_PROBABILITY", "0.5"))
PROACTIVE_SKIP_ACTIVE_MINUTES = _int("PROACTIVE_SKIP_ACTIVE_MINUTES", 120)
PROACTIVE_TICK_SECONDS = _int("PROACTIVE_TICK_SECONDS", 300)
PROACTIVE_MAX_LATE_MINUTES = _int("PROACTIVE_MAX_LATE_MINUTES", 90)

PROMPT_PATH = Path(__file__).parent / "prompt.md"
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8").strip()
