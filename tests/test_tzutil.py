import random
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

import tzutil
from tzutil import EVENING, MORNING, compute_next_slot, parse_timezone, to_tzinfo

MSK = ZoneInfo("Europe/Moscow")
WINDOWS = dict(morning=(8, 11), evening=(20, 23))


class FakeRand:
    """Deterministic stand-in: fixed coin for random(), fixed fraction for uniform()."""

    def __init__(self, coin: float = 0.99, frac: float = 0.5):
        self.coin = coin
        self.frac = frac

    def random(self) -> float:
        return self.coin

    def uniform(self, a: float, b: float) -> float:
        return a + (b - a) * self.frac


def _msk(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=MSK).astimezone(timezone.utc)


# ---------------- parse_timezone ----------------

def test_parse_timezone_iana():
    assert parse_timezone("Europe/Moscow") == "Europe/Moscow"
    assert parse_timezone("  Asia/Yekaterinburg ") == "Asia/Yekaterinburg"
    assert parse_timezone("UTC") == "UTC"


def test_parse_timezone_offsets():
    assert parse_timezone("+05:00") == "+05:00"
    assert parse_timezone("-03:30") == "-03:30"
    assert parse_timezone("UTC+05:00") == "+05:00"
    assert parse_timezone("GMT-03:30") == "-03:30"


def test_parse_timezone_invalid():
    assert parse_timezone("+25:00") is None
    assert parse_timezone("+05:75") is None
    assert parse_timezone("Mars/Olympus") is None
    assert parse_timezone("не знаю") is None
    assert parse_timezone("15:30") is None
    assert parse_timezone("") is None
    assert parse_timezone(None) is None


# ---------------- to_tzinfo ----------------

def test_to_tzinfo_offset():
    tz = to_tzinfo("+05:00")
    assert tz.utcoffset(None) == timedelta(hours=5)
    tz = to_tzinfo("-03:30")
    assert tz.utcoffset(None) == -timedelta(hours=3, minutes=30)


def test_to_tzinfo_iana():
    assert isinstance(to_tzinfo("Europe/Moscow"), ZoneInfo)


def test_to_tzinfo_garbage_raises():
    with pytest.raises(ValueError):
        to_tzinfo("Mars/Olympus")
    with pytest.raises(ValueError):
        to_tzinfo("+25:00")


# ---------------- compute_next_slot ----------------

def test_init_inside_morning_window():
    now = _msk(2026, 7, 8, 9, 0)
    at, kind = compute_next_slot(now, "Europe/Moscow", None, **WINDOWS,
                                 evening_probability=0.5, rand=FakeRand())
    assert kind == MORNING
    local = at.astimezone(MSK)
    assert local.date() == now.astimezone(MSK).date()
    assert now < at
    assert 9 <= local.hour < 11


def test_init_between_windows_coin_evening():
    now = _msk(2026, 7, 8, 15, 0)
    at, kind = compute_next_slot(now, "Europe/Moscow", None, **WINDOWS,
                                 evening_probability=0.5, rand=FakeRand(coin=0.0))
    assert kind == EVENING
    local = at.astimezone(MSK)
    assert local.date() == now.astimezone(MSK).date()
    assert 20 <= local.hour < 23


def test_init_between_windows_coin_morning():
    now = _msk(2026, 7, 8, 15, 0)
    at, kind = compute_next_slot(now, "Europe/Moscow", None, **WINDOWS,
                                 evening_probability=0.5, rand=FakeRand(coin=0.99))
    assert kind == MORNING
    local = at.astimezone(MSK)
    assert local.date() == now.astimezone(MSK).date() + timedelta(days=1)
    assert 8 <= local.hour < 11


def test_init_after_evening_window_always_tomorrow_morning():
    now = _msk(2026, 7, 8, 23, 30)
    at, kind = compute_next_slot(now, "Europe/Moscow", None, **WINDOWS,
                                 evening_probability=1.0, rand=FakeRand(coin=0.0))
    assert kind == MORNING
    assert at.astimezone(MSK).date() == now.astimezone(MSK).date() + timedelta(days=1)


def test_after_morning_coin_gives_today_evening():
    now = _msk(2026, 7, 8, 10, 30)
    at, kind = compute_next_slot(now, "Europe/Moscow", MORNING, **WINDOWS,
                                 evening_probability=0.5, rand=FakeRand(coin=0.0))
    assert kind == EVENING
    local = at.astimezone(MSK)
    assert local.date() == now.astimezone(MSK).date()
    assert 20 <= local.hour < 23


def test_after_morning_no_coin_gives_tomorrow_morning():
    now = _msk(2026, 7, 8, 10, 30)
    at, kind = compute_next_slot(now, "Europe/Moscow", MORNING, **WINDOWS,
                                 evening_probability=0.5, rand=FakeRand(coin=0.99))
    assert kind == MORNING
    assert at.astimezone(MSK).date() == now.astimezone(MSK).date() + timedelta(days=1)


def test_after_evening_gives_tomorrow_morning():
    now = _msk(2026, 7, 8, 22, 30)
    at, kind = compute_next_slot(now, "Europe/Moscow", EVENING, **WINDOWS,
                                 evening_probability=1.0, rand=FakeRand(coin=0.0))
    assert kind == MORNING
    assert at.astimezone(MSK).date() == now.astimezone(MSK).date() + timedelta(days=1)


def test_after_evening_past_midnight_gives_same_day_morning():
    # Evening slot handled with delay past midnight: next morning is TODAY's, not skipped.
    now = _msk(2026, 7, 9, 0, 20)
    at, kind = compute_next_slot(now, "Europe/Moscow", EVENING, **WINDOWS,
                                 evening_probability=0.5, rand=FakeRand())
    assert kind == MORNING
    local = at.astimezone(MSK)
    assert local.date() == now.astimezone(MSK).date()
    assert 8 <= local.hour < 11


def test_fixed_offset_timezone():
    now = datetime(2026, 7, 8, 1, 0, tzinfo=timezone.utc)  # 06:00 at +05:00
    at, kind = compute_next_slot(now, "+05:00", None, **WINDOWS,
                                 evening_probability=0.5, rand=FakeRand())
    assert kind == MORNING
    local = at.astimezone(to_tzinfo("+05:00"))
    assert local.date() == datetime(2026, 7, 8).date()
    assert 8 <= local.hour < 11


def test_slot_always_inside_window_with_real_random():
    rng = random.Random(42)
    now = _msk(2026, 7, 8, 9, 30)
    for _ in range(50):
        at, kind = compute_next_slot(now, "Europe/Moscow", None, **WINDOWS,
                                     evening_probability=0.5, rand=rng)
        local = at.astimezone(MSK)
        assert now < at
        if kind == MORNING:
            assert 8 <= local.hour < 11
        else:
            assert 20 <= local.hour < 23


def test_dst_transition_new_york():
    # US DST starts 2026-03-08 02:00: morning slot lands after the switch, still 8-11 local.
    ny = ZoneInfo("America/New_York")
    now = datetime(2026, 3, 7, 15, 0, tzinfo=ny).astimezone(timezone.utc)  # Sat afternoon EST
    at, kind = compute_next_slot(now, "America/New_York", EVENING, **WINDOWS,
                                 evening_probability=0.5, rand=FakeRand())
    assert kind == MORNING
    local = at.astimezone(ny)
    assert local.date() == datetime(2026, 3, 8).date()
    assert 8 <= local.hour < 11
    # After the switch New York is UTC-4 (EDT), not UTC-5.
    assert local.utcoffset() == -timedelta(hours=4)


def test_module_constants():
    assert tzutil.MORNING == "morning"
    assert tzutil.EVENING == "evening"
