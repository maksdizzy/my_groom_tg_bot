"""Tests for proactive.py — scheduler pass, timezone application, edge cases."""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.exceptions import TelegramForbiddenError

import db
import llm
import proactive


def _make_bot():
    bot = MagicMock()
    bot.send_message = AsyncMock()
    return bot


async def _seed_due_user(user_id=42, kind="morning", tz="Europe/Moscow", overdue="1 minute"):
    await db.ensure_user(user_id, "u", "U")
    async with db.pool().acquire() as conn:
        await conn.execute(
            f"UPDATE users SET timezone = $1, "
            f"next_proactive_at = NOW() - INTERVAL '{overdue}', "
            f"next_proactive_kind = $2 WHERE user_id = $3",
            tz, kind, user_id,
        )


async def _slot(user_id=42):
    async with db.pool().acquire() as conn:
        return await conn.fetchrow(
            "SELECT timezone, next_proactive_at, next_proactive_kind "
            "FROM users WHERE user_id = $1",
            user_id,
        )


# ---------------- run_pass: happy path ----------------

@pytest.mark.asyncio
async def test_run_pass_sends_and_reschedules(monkeypatch):
    captured: list[list[dict]] = []

    async def fake_chat(messages, **kw):
        captured.append(messages)
        return "Доброе утро, солнышко! **Как** спалось?"

    monkeypatch.setattr(llm, "chat", fake_chat)
    await _seed_due_user(kind="morning")
    bot = _make_bot()

    sent = await proactive.run_pass(bot)

    assert sent == 1
    bot.send_message.assert_awaited_once()
    assert bot.send_message.await_args.kwargs["chat_id"] == 42
    text = bot.send_message.await_args.kwargs["text"]
    assert text == "Доброе утро, солнышко! Как спалось?"  # sanitized

    # Stored as a sanitized assistant row → flows into history/summarization
    history = await db.recent_messages(42, 10)
    assert [(m["role"], m["content"]) for m in history] == [("assistant", text)]

    row = await _slot()
    assert row["next_proactive_at"] > datetime.now(timezone.utc)
    assert row["next_proactive_kind"] in ("morning", "evening")


@pytest.mark.asyncio
async def test_run_pass_prompt_contains_instruction_and_history(monkeypatch):
    captured: list[list[dict]] = []

    async def fake_chat(messages, **kw):
        captured.append(messages)
        return "с добрым утром"

    monkeypatch.setattr(llm, "chat", fake_chat)
    await _seed_due_user(kind="morning")
    await db.add_message(42, "user", "вчера был тяжёлый день")
    async with db.pool().acquire() as conn:
        # Keep the user "inactive" so the skip check doesn't trigger
        await conn.execute(
            "UPDATE messages SET created_at = NOW() - INTERVAL '10 hours' WHERE user_id = 42"
        )

    await proactive.run_pass(_make_bot())

    messages = captured[0]
    assert messages[0]["role"] == "system"
    trailing = messages[-1]
    assert trailing["role"] == "system"
    assert "утро" in trailing["content"]
    assert "местное время" in trailing["content"]
    combined = " ".join(m["content"] for m in messages)
    assert "вчера был тяжёлый день" in combined
    assert "Релевантные моменты" not in combined


@pytest.mark.asyncio
async def test_run_pass_evening_kind_uses_evening_prompt(monkeypatch):
    captured: list[list[dict]] = []

    async def fake_chat(messages, **kw):
        captured.append(messages)
        return "как прошёл день?"

    monkeypatch.setattr(llm, "chat", fake_chat)
    await _seed_due_user(kind="evening")

    await proactive.run_pass(_make_bot())
    assert "вечер" in captured[0][-1]["content"]


# ---------------- run_pass: skip / edge cases ----------------

@pytest.mark.asyncio
async def test_run_pass_skips_recently_active_user(monkeypatch):
    async def fake_chat(messages, **kw):
        raise AssertionError("LLM must not be called for an active user")

    monkeypatch.setattr(llm, "chat", fake_chat)
    await _seed_due_user()
    await db.add_message(42, "user", "я тут, болтаем")  # created_at = NOW()
    bot = _make_bot()

    sent = await proactive.run_pass(bot)

    assert sent == 0
    bot.send_message.assert_not_called()
    row = await _slot()
    assert row["next_proactive_at"] > datetime.now(timezone.utc)  # rescheduled


@pytest.mark.asyncio
async def test_run_pass_too_late_slot_reschedules_without_send(monkeypatch):
    async def fake_chat(messages, **kw):
        raise AssertionError("LLM must not be called for a too-late slot")

    monkeypatch.setattr(llm, "chat", fake_chat)
    await _seed_due_user(overdue="3 hours")  # > PROACTIVE_MAX_LATE_MINUTES (90)
    bot = _make_bot()

    sent = await proactive.run_pass(bot)

    assert sent == 0
    bot.send_message.assert_not_called()
    row = await _slot()
    assert row["next_proactive_at"] > datetime.now(timezone.utc)


@pytest.mark.asyncio
async def test_run_pass_forbidden_clears_slot_no_phantom_row(monkeypatch):
    async def fake_chat(messages, **kw):
        return "доброе утро"

    monkeypatch.setattr(llm, "chat", fake_chat)
    await _seed_due_user()
    bot = _make_bot()
    bot.send_message.side_effect = TelegramForbiddenError(
        method=MagicMock(), message="Forbidden: bot was blocked by the user"
    )

    sent = await proactive.run_pass(bot)

    assert sent == 0
    row = await _slot()
    assert row["next_proactive_at"] is None
    assert row["next_proactive_kind"] is None
    assert row["timezone"] == "Europe/Moscow"  # tz survives, only the slot is cleared
    assert await db.recent_messages(42, 10) == []  # no phantom assistant row


@pytest.mark.asyncio
async def test_run_pass_llm_failure_keeps_slot(monkeypatch):
    async def boom(messages, **kw):
        raise RuntimeError("openrouter down")

    monkeypatch.setattr(llm, "chat", boom)
    await _seed_due_user()
    before = (await _slot())["next_proactive_at"]
    bot = _make_bot()

    sent = await proactive.run_pass(bot)

    assert sent == 0
    bot.send_message.assert_not_called()
    assert (await _slot())["next_proactive_at"] == before  # retried next tick


@pytest.mark.asyncio
async def test_run_pass_corrupt_timezone_clears_it(monkeypatch):
    async def fake_chat(messages, **kw):
        return "x"

    monkeypatch.setattr(llm, "chat", fake_chat)
    await db.ensure_user(42, "u", "U")
    async with db.pool().acquire() as conn:
        # Bypass validation: garbage straight into the column
        await conn.execute(
            "UPDATE users SET timezone = 'Mars/Olympus', "
            "next_proactive_at = NOW() - INTERVAL '1 minute', "
            "next_proactive_kind = 'morning' WHERE user_id = 42"
        )
    bot = _make_bot()

    sent = await proactive.run_pass(bot)

    assert sent == 0
    row = await _slot()
    assert row["timezone"] is None
    assert row["next_proactive_at"] is None


@pytest.mark.asyncio
async def test_run_pass_one_failure_does_not_kill_the_pass(monkeypatch):
    async def fake_chat(messages, **kw):
        return "привет"

    monkeypatch.setattr(llm, "chat", fake_chat)
    await _seed_due_user(user_id=1)
    await _seed_due_user(user_id=2)
    bot = _make_bot()
    ok = AsyncMock()

    async def send(chat_id, text):
        if chat_id == 1:
            raise TelegramForbiddenError(method=MagicMock(), message="blocked")
        await ok(chat_id=chat_id, text=text)

    bot.send_message = AsyncMock(side_effect=send)

    sent = await proactive.run_pass(bot)

    assert sent == 1
    ok.assert_awaited_once()
    assert ok.await_args.kwargs["chat_id"] == 2


# ---------------- apply_timezone / ensure_scheduled ----------------

@pytest.mark.asyncio
async def test_apply_timezone_valid_sets_tz_and_slot():
    await db.ensure_user(42, "u", "U")
    assert await proactive.apply_timezone(42, "Europe/Moscow") is True
    row = await _slot()
    assert row["timezone"] == "Europe/Moscow"
    assert row["next_proactive_at"] > datetime.now(timezone.utc)


@pytest.mark.asyncio
async def test_apply_timezone_invalid_and_unchanged():
    await db.ensure_user(42, "u", "U")
    assert await proactive.apply_timezone(42, "Mars/Olympus") is False
    assert (await _slot())["timezone"] is None

    await proactive.apply_timezone(42, "Europe/Moscow")
    # Same tz again → no-op
    assert await proactive.apply_timezone(42, "Europe/Moscow") is False


@pytest.mark.asyncio
async def test_apply_timezone_change_recomputes_slot():
    await db.ensure_user(42, "u", "U")
    await proactive.apply_timezone(42, "Europe/Moscow")
    first = (await _slot())["next_proactive_at"]
    assert await proactive.apply_timezone(42, "Asia/Vladivostok") is True
    row = await _slot()
    assert row["timezone"] == "Asia/Vladivostok"
    assert row["next_proactive_at"] != first


@pytest.mark.asyncio
async def test_ensure_all_scheduled_arms_users_with_tz():
    await db.ensure_user(1, "a", "A")
    await db.ensure_user(2, "b", "B")
    await db.set_timezone(1, "Europe/Moscow")  # tz, no slot
    # user 2: no tz — must stay untouched

    await proactive.ensure_all_scheduled()

    assert (await _slot(1))["next_proactive_at"] is not None
    assert (await _slot(2))["next_proactive_at"] is None
