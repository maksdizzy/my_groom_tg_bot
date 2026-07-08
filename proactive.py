"""Proactive daily messages: the bot writes first (morning always, evening sometimes).

Single-process long-polling deployment — one scheduler loop owns all sends,
so no cross-process locking (FOR UPDATE SKIP LOCKED) is needed.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from aiogram import Bot
from aiogram.exceptions import TelegramForbiddenError

import config
import db
import llm
import memory
import tzutil
from sanitize import sanitize_reply

log = logging.getLogger(__name__)

_SEND_PAUSE_SECONDS = 0.1
_TZ_EXTRACT_DIALOG_MESSAGES = 8


def _windows() -> dict:
    return {
        "morning": (config.PROACTIVE_MORNING_START, config.PROACTIVE_MORNING_END),
        "evening": (config.PROACTIVE_EVENING_START, config.PROACTIVE_EVENING_END),
        "evening_probability": config.PROACTIVE_EVENING_PROBABILITY,
    }


async def _reschedule(user_id: int, tz: str, after_kind: str | None) -> None:
    at, kind = tzutil.compute_next_slot(
        datetime.now(timezone.utc), tz, after_kind, **_windows()
    )
    await db.set_next_proactive(user_id, at, kind)
    log.info("proactive user=%s: next slot %s at %s", user_id, kind, at.isoformat())


async def apply_timezone(user_id: int, raw_tz: str) -> bool:
    """Validate an LLM-produced timezone string, store it and arm the first slot.

    Returns True when a valid, new-or-changed timezone was stored.
    """
    tz = tzutil.parse_timezone(raw_tz)
    if tz is None:
        log.info("proactive user=%s: invalid timezone from LLM: %r", user_id, raw_tz)
        return False
    profile = await db.get_profile(user_id)
    if profile.get("timezone") == tz:
        return False
    await db.set_timezone(user_id, tz)
    await _reschedule(user_id, tz, None)
    log.info("proactive user=%s: timezone set to %s", user_id, tz)
    return True


async def maybe_extract_timezone(user_id: int) -> None:
    """Best-effort: extract the user's timezone from the recent dialog."""
    try:
        msgs = await db.recent_messages(user_id, _TZ_EXTRACT_DIALOG_MESSAGES)
        if not msgs:
            return
        raw = await llm.extract_timezone(msgs, datetime.now(timezone.utc))
        if raw:
            await apply_timezone(user_id, raw)
    except Exception as e:
        log.warning("maybe_extract_timezone failed (user=%s): %s", user_id, e)


async def ensure_scheduled(user_id: int, tz: str) -> None:
    """Arm a slot for a user who has a timezone but no schedule. Best-effort."""
    try:
        await _reschedule(user_id, tz, None)
    except ValueError:
        log.warning("proactive user=%s: corrupt timezone %r, clearing", user_id, tz)
        await db.clear_timezone(user_id)
    except Exception as e:
        log.warning("ensure_scheduled failed (user=%s): %s", user_id, e)


async def ensure_all_scheduled() -> None:
    """Startup pass: arm slots for users with a timezone but no schedule
    (manual SQL backfills, feature re-enabled, slot cleared after Forbidden)."""
    users = await db.unscheduled_users_with_timezone()
    for u in users:
        await ensure_scheduled(u["user_id"], u["timezone"])
    if users:
        log.info("proactive: armed %d unscheduled user(s)", len(users))


async def run_pass(bot: Bot) -> int:
    """One scheduler tick: handle all due users. Returns the number of sends."""
    due = await db.due_proactive_users()
    sent = 0
    for row in due:
        user_id = row["user_id"]
        tz = row["timezone"]
        kind = row["next_proactive_kind"] or tzutil.MORNING
        try:
            sent += await _handle_due_user(bot, user_id, tz, kind, row["next_proactive_at"])
        except TelegramForbiddenError:
            log.info("proactive user=%s: blocked the bot, clearing slot", user_id)
            await db.set_next_proactive(user_id, None, None)
        except ValueError:
            log.warning("proactive user=%s: corrupt timezone %r, clearing", user_id, tz)
            await db.clear_timezone(user_id)
        except Exception as e:
            # LLM errors, TelegramRetryAfter etc.: keep the slot so the next tick
            # retries; retries are bounded by PROACTIVE_MAX_LATE_MINUTES.
            log.warning("proactive send failed (user=%s): %s", user_id, e)
    return sent


async def _handle_due_user(
    bot: Bot, user_id: int, tz: str, kind: str, slot_at: datetime
) -> int:
    now = datetime.now(timezone.utc)

    if now - slot_at > timedelta(minutes=config.PROACTIVE_MAX_LATE_MINUTES):
        # Bot was down over the slot: no "доброе утро" at 17:00.
        log.info("proactive user=%s: slot %s too late, rescheduling", user_id, kind)
        await _reschedule(user_id, tz, kind)
        return 0

    last = await db.last_user_message_at(user_id)
    if last is not None and now - last < timedelta(minutes=config.PROACTIVE_SKIP_ACTIVE_MINUTES):
        log.info("proactive user=%s: recently active, skipping %s", user_id, kind)
        await _reschedule(user_id, tz, kind)
        return 0

    local_time = now.astimezone(tzutil.to_tzinfo(tz)).strftime("%H:%M")
    messages = await memory.build_proactive_messages(user_id, kind, local_time)
    reply = sanitize_reply(await llm.chat(messages, temperature=0.9, max_tokens=300))

    # Send first, store second: a Forbidden send must not leave a phantom row.
    await bot.send_message(chat_id=user_id, text=reply)
    await db.add_message(user_id, "assistant", reply)
    await _reschedule(user_id, tz, kind)
    log.info("proactive user=%s: sent %s message (%d chars)", user_id, kind, len(reply))
    await asyncio.sleep(_SEND_PAUSE_SECONDS)
    return 1
