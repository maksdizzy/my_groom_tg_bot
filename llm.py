from __future__ import annotations

import json
import logging
import re
from datetime import datetime

from openai import AsyncOpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

import config

log = logging.getLogger(__name__)

_client = AsyncOpenAI(
    api_key=config.OPENROUTER_API_KEY,
    base_url=config.OPENROUTER_BASE_URL,
)


class LLMError(Exception):
    pass


async def chat(messages: list[dict], *, temperature: float = 0.8, max_tokens: int = 600) -> str:
    last_err: Exception | None = None
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(Exception),
        reraise=False,
    ):
        with attempt:
            try:
                resp = await _client.chat.completions.create(
                    model=config.OPENROUTER_MODEL,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = resp.choices[0].message.content or ""
                if not content.strip():
                    raise LLMError("Empty response from model")
                return content.strip()
            except Exception as e:
                last_err = e
                log.warning("LLM call failed (attempt %s): %s", attempt.retry_state.attempt_number, e)
                raise

    raise LLMError(str(last_err) if last_err else "Unknown LLM error")


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict | None:
    """Best-effort JSON extraction from a model response."""
    text = text.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except (ValueError, TypeError):
        pass
    m = _JSON_BLOCK.search(text)
    if m:
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except (ValueError, TypeError):
            return None
    return None


async def summarize_and_extract(
    new_messages: list[dict],
    previous_summary: str,
    previous_facts: dict,
) -> tuple[str, dict, str | None]:
    """Return (updated_summary, updated_facts, timezone_or_none).

    timezone is only non-None when the NEW messages imply the user first named
    or changed her city/timezone; the caller validates it via tzutil.
    On parse failure falls back to a pure-summary call so we never lose progress.
    """
    sys = (
        "Ты — компрессор контекста для бота-собеседника. На вход — старое нарративное "
        "резюме, словарь известных фактов о собеседнице и новая порция её диалога. "
        "Верни СТРОГО валидный JSON без пояснений и без markdown:\n"
        '{"summary": "...", "facts": { "topic": "value", ... }}\n\n'
        f"summary — обновлённое нарративное резюме о собеседнице (до {config.SUMMARY_MAX_CHARS} "
        "символов): её настроение, темы, эмоциональные паттерны, важные события. "
        "Объединяй старое резюме с новой информацией; убирай устаревшее.\n\n"
        "facts — словарь топик→короткое значение. Используй ТОЛЬКО те топики, по которым "
        "есть конкретная информация. Известные топики:\n"
        "  name, age, work, family, pets, health, location, "
        "preferences, recurring_moods, important_people, important_dates, hobbies, notes\n"
        "Любой топик опционален. Значения — короткие строки до 200 символов. "
        "Объединяй старые факты с новой инфой; убирай явно устаревшее.\n\n"
        "Дополнительно: если из НОВЫХ сообщений явно следует, что собеседница впервые "
        'назвала или сменила город/часовой пояс ("я переехала", "я теперь в Тбилиси") — '
        'добавь в JSON поле "timezone" (IANA-имя вроде "Europe/Moscow" или смещение '
        '"+05:00"). Если про часовой пояс ничего нового нет — НЕ включай это поле.\n\n'
        "Никакого текста вне JSON. Ничего не комментируй."
    )

    new_block = "\n".join(
        f"{m['role']}: {m['content']}" for m in new_messages if m.get("role") in ("user", "assistant")
    )
    user = (
        f"Старое резюме:\n{previous_summary or '(пусто)'}\n\n"
        f"Старые факты:\n{json.dumps(previous_facts or {}, ensure_ascii=False)}\n\n"
        f"Новые сообщения:\n{new_block}\n\n"
        "Верни JSON."
    )

    raw = await chat(
        [{"role": "system", "content": sys}, {"role": "user", "content": user}],
        temperature=0.2,
        max_tokens=1200,
    )

    parsed = _extract_json(raw)
    if parsed is None:
        log.warning("summarize_and_extract: could not parse JSON, falling back to pure-summary mode")
        new_summary = await _summarize_only(new_messages, previous_summary)
        return _truncate(new_summary, config.SUMMARY_MAX_CHARS), previous_facts or {}, None

    new_summary = str(parsed.get("summary") or "").strip()
    raw_facts = parsed.get("facts") or {}
    new_facts: dict[str, str] = {}
    if isinstance(raw_facts, dict):
        for k, v in raw_facts.items():
            if not isinstance(k, str):
                continue
            if v is None:
                continue
            sv = str(v).strip()
            if sv:
                new_facts[k.strip()[:64]] = sv[:200]

    raw_tz = parsed.get("timezone")
    new_tz = raw_tz.strip() if isinstance(raw_tz, str) and raw_tz.strip() else None

    new_summary = _truncate(new_summary, config.SUMMARY_MAX_CHARS)
    new_facts = _trim_facts(new_facts, config.FACTS_MAX_CHARS)
    return new_summary, new_facts, new_tz


async def extract_timezone(dialog: list[dict], now_utc: datetime) -> str | None:
    """Extract the user's timezone from a dialog fragment.

    Returns the raw model answer (IANA name or "+HH:MM") or None; the caller
    is responsible for validation via tzutil.parse_timezone.
    """
    sys = (
        "Ты — парсер часового пояса. По фрагменту диалога определи часовой пояс "
        "собеседницы (реплики с ролью user).\n"
        f"Текущее время UTC: {now_utc:%Y-%m-%d %H:%M}.\n"
        "Правила:\n"
        '- Если она назвала город или страну — верни IANA-имя зоны, например '
        '"Europe/Moscow" или "Asia/Yekaterinburg".\n'
        '- Если она назвала только своё текущее время (например "у меня сейчас 15:30") — '
        'вычисли смещение от UTC, округли до 30 минут, верни в формате "+05:00" или "-03:30".\n'
        "- Если данных недостаточно, они противоречивы или она отказалась отвечать — верни null.\n"
        'Верни СТРОГО валидный JSON без пояснений: {"timezone": "Europe/Moscow"} '
        'или {"timezone": "+05:00"} или {"timezone": null}'
    )
    block = "\n".join(
        f"{m['role']}: {m['content']}" for m in dialog if m.get("role") in ("user", "assistant")
    )
    raw = await chat(
        [{"role": "system", "content": sys}, {"role": "user", "content": block}],
        temperature=0.0,
        max_tokens=100,
    )
    parsed = _extract_json(raw)
    if not parsed:
        return None
    tz = parsed.get("timezone")
    return tz.strip() if isinstance(tz, str) and tz.strip() else None


async def _summarize_only(new_messages: list[dict], previous_summary: str) -> str:
    sys = (
        "Ты — компрессор контекста. Сожми диалог в краткое нарративное резюме на русском "
        f"до {config.SUMMARY_MAX_CHARS} символов: кто пользователь, настроение, темы, "
        "важные факты. Если есть прошлое резюме — обнови его. Без воды и без markdown."
    )
    user_block = "\n".join(
        f"{m['role']}: {m['content']}" for m in new_messages if m.get("role") in ("user", "assistant")
    )
    payload = (
        f"Прошлое резюме:\n{previous_summary or '(пусто)'}\n\n"
        f"Новые сообщения:\n{user_block}\n\nДай обновлённое резюме."
    )
    return await chat(
        [{"role": "system", "content": sys}, {"role": "user", "content": payload}],
        temperature=0.3,
        max_tokens=500,
    )


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _trim_facts(facts: dict, char_budget: int) -> dict:
    """Hard cap on serialized facts size. Drops least-important fields if needed."""
    if not facts:
        return {}
    priority = [
        "name", "age", "work", "family", "pets", "health", "location",
        "preferences", "important_people", "important_dates",
        "hobbies", "recurring_moods", "notes",
    ]
    ordered = {k: facts[k] for k in priority if k in facts}
    for k, v in facts.items():
        if k not in ordered:
            ordered[k] = v

    out: dict[str, str] = {}
    for k, v in ordered.items():
        candidate = {**out, k: v}
        if len(json.dumps(candidate, ensure_ascii=False)) <= char_budget:
            out = candidate
        else:
            break
    return out
