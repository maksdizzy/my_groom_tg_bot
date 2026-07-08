from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

import config
import db
import guardrails
import llm
import memory
import proactive
from sanitize import sanitize_reply

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
)
log = logging.getLogger("groom-bot")

dp = Dispatcher()


@dp.message(CommandStart())
async def on_start(message: Message) -> None:
    if not message.from_user:
        return
    await db.ensure_user(
        message.from_user.id,
        message.from_user.username,
        message.from_user.first_name,
    )
    await message.answer(
        "Привет, моя хорошая. Я рядом. Расскажи, как ты сегодня?"
    )


@dp.message(Command("reset"))
async def on_reset(message: Message) -> None:
    if not message.from_user:
        return
    await db.reset_user(message.from_user.id)
    await message.answer("Я всё забыл и начинаю заново. Здравствуй ещё раз.")


@dp.message(Command("help"))
async def on_help(message: Message) -> None:
    await message.answer(
        "Я твой виртуальный собеседник.\n"
        "/start — начать\n"
        "/reset — стереть нашу историю\n"
        "Просто пиши мне — я отвечу."
    )


@dp.message()
async def on_text(message: Message) -> None:
    if not message.from_user or not message.text:
        return

    user_id = message.from_user.id
    user_row = await db.ensure_user(
        user_id,
        message.from_user.username,
        message.from_user.first_name,
    )
    if user_row.get("is_banned"):
        return

    if (
        config.PROACTIVE_ENABLED
        and user_row.get("timezone")
        and user_row.get("next_proactive_at") is None
    ):
        # Re-arm the slot (cleared after a Forbidden send, or set via manual SQL).
        asyncio.create_task(proactive.ensure_scheduled(user_id, user_row["timezone"]))

    text = message.text.strip()

    guard = guardrails.check_text(text)
    if not guard.ok:
        if guard.reply:
            await message.answer(guard.reply)
        return

    rate = await guardrails.check_rate_limit(user_id)
    if not rate.ok:
        if rate.reply:
            await message.answer(rate.reply)
        return

    await db.log_rate_event(user_id)

    try:
        await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)
    except Exception:
        pass

    try:
        messages = await memory.build_messages(user_id, text)
        reply = await llm.chat(messages)
    except Exception as e:
        log.exception("LLM failure for user %s: %s", user_id, e)
        await message.answer("Что-то я задумался. Напиши мне ещё раз через минутку?")
        return

    reply = sanitize_reply(reply)

    user_msg_id = await db.add_message(user_id, "user", text)
    assistant_msg_id = await db.add_message(user_id, "assistant", reply)

    await message.answer(reply)

    asyncio.create_task(_summarize_then_apply_tz(user_id))
    asyncio.create_task(memory.embed_last_pair(user_id, user_msg_id, assistant_msg_id))
    if config.PROACTIVE_ENABLED and not user_row.get("timezone"):
        asyncio.create_task(proactive.maybe_extract_timezone(user_id))


async def _summarize_then_apply_tz(user_id: int) -> None:
    tz_raw = await memory.maybe_summarize_and_extract(user_id)
    if tz_raw:
        await proactive.apply_timezone(user_id, tz_raw)


async def _periodic_prune() -> None:
    while True:
        try:
            await db.prune_rate_events()
        except Exception as e:
            log.warning("Prune failed: %s", e)
        await asyncio.sleep(3600)


async def _periodic_proactive(bot: Bot) -> None:
    while True:
        try:
            sent = await proactive.run_pass(bot)
            if sent:
                log.info("Proactive pass: %d message(s) sent", sent)
        except Exception as e:
            log.warning("Proactive pass failed: %s", e)
        await asyncio.sleep(config.PROACTIVE_TICK_SECONDS)


async def main() -> None:
    await db.init()
    bot = Bot(token=config.TELEGRAM_BOT_TOKEN)
    pruner = asyncio.create_task(_periodic_prune())
    scheduler: asyncio.Task | None = None
    if config.PROACTIVE_ENABLED:
        await proactive.ensure_all_scheduled()
        scheduler = asyncio.create_task(_periodic_proactive(bot))
    try:
        log.info("Bot starting (model=%s)", config.OPENROUTER_MODEL)
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        pruner.cancel()
        if scheduler is not None:
            scheduler.cancel()
        await bot.session.close()
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
