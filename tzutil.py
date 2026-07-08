"""Pure timezone parsing and proactive-slot math.

Stdlib only, no project imports — memory.py and proactive.py both depend on
this module, so it must stay dependency-free to avoid import cycles.

Timezone strings are either IANA names ("Europe/Moscow") or fixed UTC offsets
("+05:00"). Fixed offsets never follow DST — acceptable degradation for users
who only told us their current local time.
"""
from __future__ import annotations

import random
import re
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

MORNING = "morning"
EVENING = "evening"

_OFFSET_RE = re.compile(r"^([+-])(\d{2}):(\d{2})$")
_MAX_OFFSET_HOURS = 14


def parse_timezone(raw: str | None) -> str | None:
    """Validate an LLM-produced timezone string.

    Returns the IANA name as-is, a canonical "+HH:MM" offset, or None.
    """
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val:
        return None

    upper = val.upper()
    for prefix in ("UTC", "GMT"):
        if upper.startswith(prefix) and len(val) > len(prefix):
            val = val[len(prefix):].strip()
            break

    m = _OFFSET_RE.match(val)
    if m:
        hours, minutes = int(m.group(2)), int(m.group(3))
        if hours > _MAX_OFFSET_HOURS or minutes >= 60:
            return None
        return f"{m.group(1)}{hours:02d}:{minutes:02d}"

    try:
        ZoneInfo(val)
    except Exception:
        return None
    return val


def to_tzinfo(tz_str: str) -> tzinfo:
    """Convert a stored timezone string to a tzinfo. Raises ValueError on garbage."""
    m = _OFFSET_RE.match(tz_str or "")
    if m:
        hours, minutes = int(m.group(2)), int(m.group(3))
        if hours > _MAX_OFFSET_HOURS or minutes >= 60:
            raise ValueError(f"Invalid UTC offset: {tz_str}")
        sign = 1 if m.group(1) == "+" else -1
        return timezone(sign * timedelta(hours=hours, minutes=minutes))
    try:
        return ZoneInfo(tz_str)
    except Exception as e:
        raise ValueError(f"Invalid timezone: {tz_str}") from e


def compute_next_slot(
    now_utc: datetime,
    tz_str: str,
    after_kind: str | None,
    *,
    morning: tuple[int, int],
    evening: tuple[int, int],
    evening_probability: float,
    rand: random.Random | None = None,
) -> tuple[datetime, str]:
    """Pick the next proactive slot after `now_utc`, in the user's local time.

    after_kind is the kind just handled (sent or skipped): after MORNING an
    evening slot is scheduled with `evening_probability`, otherwise the next
    morning; after EVENING — the next morning. after_kind=None initializes
    from scratch (first slot that is still reachable today).

    Returns (aware UTC datetime, kind). Slot time is uniform-random inside the
    window; when `now` is already inside the window the lower bound is now+1min.
    """
    rng = rand if rand is not None else random.Random()
    tz = to_tzinfo(tz_str)
    now_local = now_utc.astimezone(tz)
    today = now_local.date()

    def pick(day: date, window: tuple[int, int], kind: str) -> tuple[datetime, str] | None:
        start = datetime.combine(day, time(hour=window[0]), tzinfo=tz)
        end = datetime.combine(day, time(hour=window[1]), tzinfo=tz)
        lower = max(start, now_local + timedelta(minutes=1))
        if lower >= end:
            return None
        offset = rng.uniform(0, (end - lower).total_seconds())
        target = lower + timedelta(seconds=offset)
        return target.astimezone(timezone.utc), kind

    def next_morning(include_today: bool) -> tuple[datetime, str]:
        slot = pick(today, morning, MORNING) if include_today else None
        slot = slot or pick(today + timedelta(days=1), morning, MORNING)
        assert slot is not None  # a full future-day window always yields a slot
        return slot

    wants_evening = rng.random() < evening_probability

    if after_kind == MORNING:
        # Today's morning was just handled — never pick it again (double-send).
        if wants_evening:
            return pick(today, evening, EVENING) or next_morning(include_today=False)
        return next_morning(include_today=False)

    if after_kind == EVENING:
        # Usually tomorrow; today's morning only when handled past midnight.
        return next_morning(include_today=True)

    # Initialization: first still-reachable slot today, else next morning.
    slot = pick(today, morning, MORNING)
    if slot:
        return slot
    if wants_evening:
        slot = pick(today, evening, EVENING)
        if slot:
            return slot
    return next_morning(include_today=False)
