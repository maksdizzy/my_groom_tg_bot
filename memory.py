from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

import config
import db
import embeddings
import llm
import tzutil

log = logging.getLogger(__name__)

TZ_REASK_DAYS = 1

_TZ_QUESTION_PROMPT = (
    "Важно: ты пока не знаешь, в каком часовом поясе она живёт, а без этого не "
    "сможешь писать ей первым по утрам. В этом ответе ОБЯЗАТЕЛЬНО, помимо реакции "
    "на её сообщение, мягко и в своём стиле спроси, сколько у неё сейчас времени "
    "или в каком она городе — например: «кстати, солнышко, а сколько у тебя сейчас "
    "времени? хочу знать, когда у тебя утро, чтобы не разбудить». Встрой вопрос "
    "естественно, не превращай в анкету и не объясняй технических причин. "
    "Только если она уже явно отказывалась отвечать — не спрашивай."
)

_PROACTIVE_PROMPTS = {
    tzutil.MORNING: (
        "Сейчас у неё утро, местное время {local_time}. Она тебе ничего не писала — "
        "ты пишешь первым. Напиши короткое (1-3 предложения) тёплое утреннее "
        "сообщение в своём стиле: пожелай доброго утра и спроси что-нибудь живое — "
        "как спалось, что снилось, какие планы на день. Опирайся на то, что знаешь "
        "о ней и о чём вы говорили в последнее время, но не пересказывай это. "
        "Обязательно напиши иначе, чем твои прошлые утренние сообщения из истории. "
        "Не извиняйся, что пишешь первым, и не упоминай, что это запланированное "
        "сообщение."
    ),
    tzutil.EVENING: (
        "Сейчас у неё вечер, местное время {local_time}. Она тебе ничего не писала — "
        "ты пишешь первым. Напиши короткое (1-3 предложения) тёплое вечернее "
        "сообщение в своём стиле: спроси, как прошёл её день, поддержи, пожелай "
        "уютного вечера. Опирайся на контекст ваших разговоров, но без пересказа. "
        "Обязательно напиши иначе, чем твои прошлые вечерние сообщения из истории. "
        "Не извиняйся, что пишешь первым."
    ),
}


def _format_facts(facts: dict) -> str:
    if not facts:
        return ""
    lines = []
    for k, v in facts.items():
        v_str = str(v).strip()
        if not v_str:
            continue
        lines.append(f"- {k}: {v_str}")
    return "\n".join(lines)


def _base_parts(profile: dict) -> list[str]:
    """Shared system-prompt layers: style, identity, facts, summary."""
    parts: list[str] = [config.SYSTEM_PROMPT]

    name = (profile.get("first_name") or "").strip()
    username = (profile.get("tg_username") or "").strip()
    identity_bits: list[str] = []
    if name:
        identity_bits.append(f"имя — {name}")
    if username:
        identity_bits.append(f"ник в Telegram — @{username}")
    if identity_bits:
        parts.append("Собеседница: " + ", ".join(identity_bits) + ".")

    facts: dict = {}
    raw_facts = profile.get("facts_json") or "{}"
    try:
        loaded = json.loads(raw_facts)
        if isinstance(loaded, dict):
            facts = loaded
    except (ValueError, TypeError):
        facts = {}
    facts_block = _format_facts(facts)
    if facts_block:
        parts.append("Что я о ней знаю:\n" + facts_block)

    summary = (profile.get("summary") or "").strip()
    if summary:
        parts.append("Резюме предыдущих разговоров:\n" + summary)

    return parts


def _tz_question_due(profile: dict) -> bool:
    if not config.PROACTIVE_ENABLED or profile.get("timezone") is not None:
        return False
    asked_at = profile.get("tz_asked_at")
    if asked_at is None:
        return True
    return datetime.now(timezone.utc) - asked_at > timedelta(days=TZ_REASK_DAYS)


async def build_messages(user_id: int, user_text: str) -> list[dict]:
    profile = await db.get_profile(user_id)
    history = await db.recent_messages(user_id, config.HISTORY_WINDOW)

    parts = _base_parts(profile)

    retrieved = await _retrieve(user_id, user_text, history)
    if retrieved:
        parts.append(
            "Релевантные моменты из старых разговоров "
            "(используй для контекста, без точных цитат):\n" + retrieved
        )

    messages: list[dict] = [{"role": "system", "content": "\n\n".join(parts)}]
    messages.extend({"role": m["role"], "content": m["content"]} for m in history)
    messages.append({"role": "user", "content": user_text})

    if _tz_question_due(profile):
        # Trailing position: models follow end-of-context instructions far more
        # reliably than ones buried inside the big system prompt.
        messages.append({"role": "system", "content": _TZ_QUESTION_PROMPT})
        # Write-on-read: throttles the question without changing the call contract.
        await db.mark_tz_asked(user_id)

    return messages


async def _retrieve(user_id: int, user_text: str, history: list[dict]) -> str:
    if config.RETRIEVAL_TOP_K <= 0:
        return ""
    try:
        vec = await embeddings.embed_text(user_text)
    except Exception as e:
        log.warning("Embedding for retrieval failed: %s", e)
        return ""

    exclude_ids = {m["id"] for m in history if isinstance(m.get("id"), int)}
    try:
        hits = await db.search_similar(
            user_id=user_id,
            embedding=vec,
            top_k=config.RETRIEVAL_TOP_K,
            min_similarity=config.RETRIEVAL_MIN_SIMILARITY,
            exclude_msg_ids=exclude_ids,
        )
    except Exception as e:
        log.warning("Vector search failed: %s", e)
        return ""

    if not hits:
        log.info("retrieval user=%s: no chunks above similarity=%.2f", user_id, config.RETRIEVAL_MIN_SIMILARITY)
        return ""

    summary_ids = [(h["chunk_id"], round(float(h["similarity"]), 3)) for h in hits]
    log.info("retrieval user=%s: %d chunk(s) %s", user_id, len(hits), summary_ids)

    lines = []
    for h in hits:
        snippet = h["chunk_text"].replace("\n", " ").strip()
        if len(snippet) > 300:
            snippet = snippet[:299] + "…"
        lines.append(f"- {snippet}")
    return "\n".join(lines)


async def maybe_summarize_and_extract(user_id: int) -> str | None:
    """Incremental summarization + fact extraction.

    Triggers when at least SUMMARIZE_EVERY unsummarized messages exist outside
    the recent window, AND total non-system message count is past SUMMARIZE_AFTER.

    Returns the raw timezone string when the LLM detected a new/changed one
    (the caller applies it via proactive.apply_timezone), else None.
    """
    total = await db.count_messages(user_id)
    if total <= config.SUMMARIZE_AFTER:
        return None

    new_msgs = await db.unsummarized_messages(user_id, exclude_recent=config.HISTORY_WINDOW)
    if len(new_msgs) < config.SUMMARIZE_EVERY:
        return None

    profile = await db.get_profile(user_id)
    previous_summary = profile.get("summary") or ""
    try:
        previous_facts = json.loads(profile.get("facts_json") or "{}")
        if not isinstance(previous_facts, dict):
            previous_facts = {}
    except (ValueError, TypeError):
        previous_facts = {}

    try:
        new_summary, new_facts, new_tz = await llm.summarize_and_extract(
            new_msgs, previous_summary, previous_facts
        )
    except Exception as e:
        log.warning("summarize_and_extract failed for user %s: %s", user_id, e)
        return None

    last_id = max(int(m["id"]) for m in new_msgs)
    await db.mark_summarized(
        user_id=user_id,
        last_msg_id=last_id,
        new_summary=new_summary,
        new_facts_json=json.dumps(new_facts, ensure_ascii=False),
    )
    log.info(
        "Summarized user=%s, msgs=%d, summary_len=%d, facts=%d, last_id=%d",
        user_id, len(new_msgs), len(new_summary), len(new_facts), last_id,
    )
    return new_tz


async def build_proactive_messages(user_id: int, kind: str, local_time_str: str) -> list[dict]:
    """Message list for a bot-initiated greeting: shared layers + history +
    a trailing system instruction. No retrieval (nothing to embed) and no user turn."""
    profile = await db.get_profile(user_id)
    history = await db.recent_messages(user_id, config.HISTORY_WINDOW)

    parts = _base_parts(profile)
    instruction = _PROACTIVE_PROMPTS[kind].format(local_time=local_time_str)

    messages: list[dict] = [{"role": "system", "content": "\n\n".join(parts)}]
    messages.extend({"role": m["role"], "content": m["content"]} for m in history)
    messages.append({"role": "system", "content": instruction})
    return messages


async def embed_last_pair(user_id: int, user_msg_id: int, assistant_msg_id: int) -> None:
    """Embed the user+assistant pair and store in pgvector. Best-effort."""
    try:
        async with db.pool().acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, role, content FROM messages WHERE id IN ($1, $2) ORDER BY id ASC",
                user_msg_id, assistant_msg_id,
            )
        if len(rows) != 2:
            log.warning("embed_last_pair: expected 2 messages, got %d", len(rows))
            return

        user_row = next((r for r in rows if r["role"] == "user"), None)
        asst_row = next((r for r in rows if r["role"] == "assistant"), None)
        if not user_row or not asst_row:
            return

        chunk, vec = await embeddings.embed_pair(user_row["content"], asst_row["content"])
        await db.save_embedding_chunk(
            user_id=user_id,
            first_msg_id=int(user_row["id"]),
            last_msg_id=int(asst_row["id"]),
            chunk_text=chunk,
            embedding=vec,
        )
    except Exception as e:
        log.warning("embed_last_pair failed (user=%s): %s", user_id, e)
