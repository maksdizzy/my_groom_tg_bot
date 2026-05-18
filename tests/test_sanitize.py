import bot


def test_sanitize_strips_bold():
    assert bot.sanitize_reply("ищешь **атмосферу и вайб**") == "ищешь атмосферу и вайб"


def test_sanitize_strips_underscored_italic():
    assert bot.sanitize_reply("__нежно__") == "нежно"


def test_sanitize_replaces_em_dash():
    assert bot.sanitize_reply("Париж — это волшебно") == "Париж - это волшебно"


def test_sanitize_replaces_en_dash():
    assert bot.sanitize_reply("2026–2027") == "2026-2027"


def test_sanitize_preserves_normal_text():
    src = "Я здесь, моя хорошая. 💙"
    assert bot.sanitize_reply(src) == src


def test_sanitize_multiline():
    src = "**первая** строка\nвторая — строка\n**третья**"
    assert bot.sanitize_reply(src) == "первая строка\nвторая - строка\nтретья"


def test_sanitize_empty_safe():
    assert bot.sanitize_reply("") == ""


def test_sanitize_bold_with_emoji():
    assert bot.sanitize_reply("**Марэ** 🌹") == "Марэ 🌹"
