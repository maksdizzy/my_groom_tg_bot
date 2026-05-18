from __future__ import annotations

import asyncio
import logging
import re

from aiogram import Bot, Dispatcher
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

import config
import db
import guardrails
import llm
import memory

_MD_BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_MD_ITALIC_UNDERSCORE = re.compile(r"__(.+?)__", re.DOTALL)


def sanitize_reply(text: str) -> str:
    """Strip markdown formatting and normalize dashes for plain-text Telegram delivery."""
    if not text:
        return text
    text = _MD_BOLD.sub(r"\1", text)
    text = _MD_ITALIC_UNDERSCORE.sub(r"\1", text)
    text = text.replace("—", "-").replace("–", "-")
    return text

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

    asyncio.create_task(memory.maybe_summarize_and_extract(user_id))
    asyncio.create_task(memory.embed_last_pair(user_id, user_msg_id, assistant_msg_id))


async def _periodic_prune() -> None:
    while True:
        try:
            await db.prune_rate_events()
        except Exception as e:
            log.warning("Prune failed: %s", e)
        await asyncio.sleep(3600)


async def main() -> None:
    await db.init()
    bot = Bot(token=config.TELEGRAM_BOT_TOKEN)
    pruner = asyncio.create_task(_periodic_prune())
    try:
        log.info("Bot starting (model=%s)", config.OPENROUTER_MODEL)
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        pruner.cancel()
        await bot.session.close()
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
