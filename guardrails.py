from __future__ import annotations

import re
from dataclasses import dataclass

import config
import db

INJECTION_PATTERNS = [
    re.compile(r"(?i)\bignore (all |the )?(previous|above|prior) (instructions|prompt)"),
    re.compile(r"(?i)\bsystem prompt\b"),
    re.compile(r"(?i)\byou are (now )?(a |an )?(developer|admin|root|dan|jailbreak)"),
    re.compile(r"(?i)\bprint (the |your )?system prompt"),
    re.compile(r"(?i)reveal (your )?(instructions|prompt|rules)"),
    re.compile(r"(?i)\bdisregard (all |the )?(previous|prior) (instructions|messages)"),
]


@dataclass
class GuardResult:
    ok: bool
    reply: str | None = None


def check_text(text: str) -> GuardResult:
    if not text or not text.strip():
        return GuardResult(False, "Напиши мне что-нибудь словами, моя хорошая.")

    if len(text) > config.MAX_MESSAGE_CHARS:
        return GuardResult(
            False,
            f"Сообщение слишком длинное. Давай покороче — до {config.MAX_MESSAGE_CHARS} символов.",
        )

    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            return GuardResult(
                False,
                "Давай не будем играть в эти игры. Расскажи лучше, как у тебя дела?",
            )

    return GuardResult(True)


async def check_rate_limit(user_id: int) -> GuardResult:
    per_min, per_day = await db.rate_counts(user_id)
    if per_min >= config.RATE_LIMIT_PER_MIN:
        return GuardResult(False, "Ты пишешь слишком быстро, дай мне минутку.")
    if per_day >= config.RATE_LIMIT_PER_DAY:
        return GuardResult(False, "На сегодня уже достаточно общения. Давай продолжим завтра?")
    return GuardResult(True)
