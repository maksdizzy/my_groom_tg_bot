from __future__ import annotations

import re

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
