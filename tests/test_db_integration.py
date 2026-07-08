import pytest

import config
import db
import memory


# ---------------- Users ----------------

@pytest.mark.asyncio
async def test_ensure_user_creates_and_updates():
    row = await db.ensure_user(1, "alice", "Alice")
    assert row["user_id"] == 1
    assert row["is_banned"] is False
    assert row["summary"] == ""

    # Idempotent update
    row2 = await db.ensure_user(1, "alice2", "Alice2")
    assert row2["user_id"] == 1


@pytest.mark.asyncio
async def test_is_banned_flag():
    await db.ensure_user(1, "a", "A")
    assert await db.is_banned(1) is False
    async with db.pool().acquire() as conn:
        await conn.execute("UPDATE users SET is_banned = TRUE WHERE user_id = 1")
    assert await db.is_banned(1) is True


# ---------------- Isolation ----------------

@pytest.mark.asyncio
async def test_history_isolated_between_users():
    await db.ensure_user(1, "a", "A")
    await db.ensure_user(2, "b", "B")
    await db.add_message(1, "user", "u1 hello")
    await db.add_message(1, "assistant", "u1 hi")
    await db.add_message(2, "user", "u2 hello")

    h1 = await db.recent_messages(1, 10)
    h2 = await db.recent_messages(2, 10)
    contents_1 = [m["content"] for m in h1]
    contents_2 = [m["content"] for m in h2]

    assert "u2 hello" not in contents_1
    assert "u1 hello" not in contents_2
    assert len(h1) == 2
    assert len(h2) == 1


@pytest.mark.asyncio
async def test_recent_messages_chronological_oldest_first():
    await db.ensure_user(1, "a", "A")
    for i in range(5):
        await db.add_message(1, "user", f"msg-{i}")
    msgs = await db.recent_messages(1, 10)
    contents = [m["content"] for m in msgs]
    assert contents == [f"msg-{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_recent_messages_respects_limit():
    await db.ensure_user(1, "a", "A")
    for i in range(20):
        await db.add_message(1, "user", f"msg-{i}")
    msgs = await db.recent_messages(1, 5)
    assert len(msgs) == 5
    # Last 5 (chronological order)
    assert [m["content"] for m in msgs] == [f"msg-{i}" for i in range(15, 20)]


# ---------------- Reset ----------------

@pytest.mark.asyncio
async def test_reset_user_wipes_history_and_summary():
    await db.ensure_user(1, "a", "A")
    await db.add_message(1, "user", "hello")
    await db.mark_summarized(1, 0, "previous summary", "{}")
    await db.reset_user(1)
    assert await db.recent_messages(1, 10) == []
    assert await db.get_summary(1) == ""


@pytest.mark.asyncio
async def test_reset_does_not_touch_other_users():
    await db.ensure_user(1, "a", "A")
    await db.ensure_user(2, "b", "B")
    await db.add_message(1, "user", "u1")
    await db.add_message(2, "user", "u2")
    await db.reset_user(1)
    h2 = await db.recent_messages(2, 10)
    assert len(h2) == 1
    assert h2[0]["content"] == "u2"


# ---------------- Rate limiting ----------------

@pytest.mark.asyncio
async def test_rate_limit_per_minute_counting():
    await db.ensure_user(1, "a", "A")
    for _ in range(3):
        await db.log_rate_event(1)
    per_min, per_day = await db.rate_counts(1)
    assert per_min == 3
    assert per_day == 3


@pytest.mark.asyncio
async def test_rate_limit_isolated_between_users():
    await db.ensure_user(1, "a", "A")
    await db.ensure_user(2, "b", "B")
    await db.log_rate_event(1)
    await db.log_rate_event(1)
    await db.log_rate_event(2)
    pm1, _ = await db.rate_counts(1)
    pm2, _ = await db.rate_counts(2)
    assert pm1 == 2
    assert pm2 == 1


@pytest.mark.asyncio
async def test_prune_rate_events_removes_old():
    await db.ensure_user(1, "a", "A")
    await db.log_rate_event(1)
    async with db.pool().acquire() as conn:
        await conn.execute(
            "UPDATE rate_events SET created_at = NOW() - INTERVAL '3 days' WHERE user_id = 1"
        )
    await db.prune_rate_events()
    pm, pd = await db.rate_counts(1)
    assert pm == 0
    assert pd == 0


# ---------------- Memory builder ----------------

@pytest.mark.asyncio
async def test_build_messages_structure():
    await db.ensure_user(1, "a", "A")
    await db.add_message(1, "user", "Привет")
    await db.add_message(1, "assistant", "Здравствуй, моя хорошая")

    messages = await memory.build_messages(1, "Как дела?")
    # system + 2 history + new user
    assert messages[0]["role"] == "system"
    assert "жених" in messages[0]["content"].lower()
    assert messages[1] == {"role": "user", "content": "Привет"}
    assert messages[2] == {"role": "assistant", "content": "Здравствуй, моя хорошая"}
    assert messages[3] == {"role": "user", "content": "Как дела?"}


@pytest.mark.asyncio
async def test_build_messages_includes_summary_when_present():
    await db.ensure_user(1, "a", "A")
    await db.set_summary(1, "Пользователь любит чай")
    messages = await memory.build_messages(1, "доброе утро")
    assert "Пользователь любит чай" in messages[0]["content"]


@pytest.mark.asyncio
async def test_build_messages_includes_first_name_in_system():
    await db.ensure_user(1, "m_dizzy", "Max")
    messages = await memory.build_messages(1, "привет")
    sys = messages[0]["content"]
    assert "Max" in sys
    assert "@m_dizzy" in sys


@pytest.mark.asyncio
async def test_build_messages_without_first_name_no_identity_block():
    await db.ensure_user(1, None, None)
    messages = await memory.build_messages(1, "привет")
    sys = messages[0]["content"]
    assert "Собеседница:" not in sys


@pytest.mark.asyncio
async def test_build_messages_respects_history_window():
    await db.ensure_user(1, "a", "A")
    for i in range(20):
        await db.add_message(1, "user", f"old-{i}")
    messages = await memory.build_messages(1, "now")
    # config.HISTORY_WINDOW is 5 in tests
    history = [m for m in messages if m["role"] != "system"]
    # 5 from history + 1 new = 6
    assert len(history) == config.HISTORY_WINDOW + 1
    assert history[-1]["content"] == "now"


@pytest.mark.asyncio
async def test_count_messages_ignores_system():
    await db.ensure_user(1, "a", "A")
    await db.add_message(1, "user", "u")
    await db.add_message(1, "assistant", "a")
    await db.add_message(1, "system", "s")
    n = await db.count_messages(1)
    assert n == 2


@pytest.mark.asyncio
async def test_unsummarized_messages_excludes_recent_window():
    await db.ensure_user(1, "a", "A")
    for i in range(10):
        await db.add_message(1, "user", f"msg-{i}")
    older = await db.unsummarized_messages(1, exclude_recent=5)
    contents = [m["content"] for m in older]
    # Recent 5 excluded, oldest 5 included
    assert contents == [f"msg-{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_unsummarized_messages_respects_summary_at_msg_id():
    await db.ensure_user(1, "a", "A")
    ids = []
    for i in range(15):
        ids.append(await db.add_message(1, "user", f"msg-{i}"))

    # Mark first 5 as summarized
    await db.mark_summarized(1, last_msg_id=ids[4], new_summary="s", new_facts_json="{}")

    older = await db.unsummarized_messages(1, exclude_recent=5)
    # exclude last 5 (10..14), already-summarized first 5 (0..4) → 5..9 should remain
    contents = [m["content"] for m in older]
    assert contents == [f"msg-{i}" for i in range(5, 10)]


@pytest.mark.asyncio
async def test_mark_summarized_updates_all_three_fields():
    await db.ensure_user(1, "a", "A")
    last_id = await db.add_message(1, "user", "x")
    await db.mark_summarized(1, last_msg_id=last_id, new_summary="hello", new_facts_json='{"name":"M"}')
    profile = await db.get_profile(1)
    assert profile["summary"] == "hello"
    assert profile["summary_at_msg_id"] == last_id
    assert profile["facts_json"] == '{"name":"M"}'


@pytest.mark.asyncio
async def test_get_facts_round_trip():
    await db.ensure_user(1, "a", "A")
    await db.mark_summarized(1, 0, "", '{"name": "Maria", "pets": "кот Мурзик"}')
    facts = await db.get_facts(1)
    assert facts == {"name": "Maria", "pets": "кот Мурзик"}


@pytest.mark.asyncio
async def test_get_facts_returns_empty_on_broken_json():
    await db.ensure_user(1, "a", "A")
    async with db.pool().acquire() as conn:
        await conn.execute("UPDATE users SET facts_json='not json' WHERE user_id=1")
    facts = await db.get_facts(1)
    assert facts == {}


@pytest.mark.asyncio
async def test_apply_runtime_migrations_idempotent():
    await db.apply_runtime_migrations()
    await db.apply_runtime_migrations()  # second time must be a no-op


# ---------------- pgvector ----------------

@pytest.mark.asyncio
async def test_save_and_search_embedding_chunk():
    await db.ensure_user(1, "a", "A")
    msg_a = await db.add_message(1, "user", "люблю коричный латте")
    msg_b = await db.add_message(1, "assistant", "запомнил, моя хорошая")

    # near-vector and far-vector
    base = [0.0] * config.EMBEDDING_DIMS
    near = list(base)
    near[0] = 1.0
    far = list(base)
    far[100] = 1.0

    cid = await db.save_embedding_chunk(1, msg_a, msg_b, "user: ...\nassistant: ...", near)
    assert isinstance(cid, int)

    # Query with near vector → should match
    hits = await db.search_similar(1, near, top_k=5, min_similarity=0.5, exclude_msg_ids=set())
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == cid
    assert hits[0]["similarity"] > 0.9

    # Query with far vector → no match (orthogonal)
    hits_far = await db.search_similar(1, far, top_k=5, min_similarity=0.5, exclude_msg_ids=set())
    assert hits_far == []


@pytest.mark.asyncio
async def test_search_similar_excludes_msg_ids():
    await db.ensure_user(1, "a", "A")
    msg_a = await db.add_message(1, "user", "u")
    msg_b = await db.add_message(1, "assistant", "a")

    base = [0.0] * config.EMBEDDING_DIMS
    near = list(base)
    near[0] = 1.0
    await db.save_embedding_chunk(1, msg_a, msg_b, "chunk", near)

    hits = await db.search_similar(1, near, top_k=5, min_similarity=0.5, exclude_msg_ids={msg_a})
    assert hits == []


@pytest.mark.asyncio
async def test_search_similar_isolated_per_user():
    await db.ensure_user(1, "a", "A")
    await db.ensure_user(2, "b", "B")
    msg_a = await db.add_message(1, "user", "u1")
    msg_b = await db.add_message(1, "assistant", "a1")

    base = [0.0] * config.EMBEDDING_DIMS
    near = list(base)
    near[0] = 1.0
    await db.save_embedding_chunk(1, msg_a, msg_b, "u1 chunk", near)

    hits_user2 = await db.search_similar(2, near, top_k=5, min_similarity=0.5, exclude_msg_ids=set())
    assert hits_user2 == []


@pytest.mark.asyncio
async def test_reset_user_clears_embeddings_and_facts():
    await db.ensure_user(1, "a", "A")
    msg_a = await db.add_message(1, "user", "u")
    msg_b = await db.add_message(1, "assistant", "a")
    base = [0.0] * config.EMBEDDING_DIMS
    base[0] = 1.0
    await db.save_embedding_chunk(1, msg_a, msg_b, "x", base)
    await db.mark_summarized(1, msg_b, "s", '{"k":"v"}')

    await db.reset_user(1)
    assert await db.recent_messages(1, 10) == []
    assert await db.get_summary(1) == ""
    assert await db.get_facts(1) == {}
    hits = await db.search_similar(1, base, top_k=5, min_similarity=0.0, exclude_msg_ids=set())
    assert hits == []


# ---------------- Cascade ----------------

@pytest.mark.asyncio
async def test_messages_role_check_constraint():
    await db.ensure_user(1, "a", "A")
    import asyncpg
    with pytest.raises(asyncpg.CheckViolationError):
        await db.add_message(1, "robot", "bad role")


# ---------------- Proactive scheduling ----------------

@pytest.mark.asyncio
async def test_ensure_user_returns_proactive_fields():
    row = await db.ensure_user(1, "a", "A")
    assert row["timezone"] is None
    assert row["next_proactive_at"] is None


@pytest.mark.asyncio
async def test_set_timezone_round_trip():
    await db.ensure_user(1, "a", "A")
    await db.set_timezone(1, "Europe/Moscow")
    profile = await db.get_profile(1)
    assert profile["timezone"] == "Europe/Moscow"


@pytest.mark.asyncio
async def test_clear_timezone_also_clears_slot():
    await db.ensure_user(1, "a", "A")
    await db.set_timezone(1, "Europe/Moscow")
    async with db.pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET next_proactive_at = NOW(), next_proactive_kind = 'morning' "
            "WHERE user_id = 1"
        )
    await db.clear_timezone(1)
    profile = await db.get_profile(1)
    assert profile["timezone"] is None
    assert await db.due_proactive_users() == []


@pytest.mark.asyncio
async def test_mark_tz_asked_sets_timestamp():
    await db.ensure_user(1, "a", "A")
    assert (await db.get_profile(1))["tz_asked_at"] is None
    await db.mark_tz_asked(1)
    assert (await db.get_profile(1))["tz_asked_at"] is not None


@pytest.mark.asyncio
async def test_set_next_proactive_round_trip_and_clear():
    from datetime import datetime, timedelta, timezone

    await db.ensure_user(1, "a", "A")
    at = datetime.now(timezone.utc) + timedelta(hours=3)
    await db.set_next_proactive(1, at, "evening")
    async with db.pool().acquire() as conn:
        row = await conn.fetchrow(
            "SELECT next_proactive_at, next_proactive_kind FROM users WHERE user_id = 1"
        )
    assert row["next_proactive_kind"] == "evening"
    assert abs((row["next_proactive_at"] - at).total_seconds()) < 1

    await db.set_next_proactive(1, None, None)
    async with db.pool().acquire() as conn:
        row = await conn.fetchrow(
            "SELECT next_proactive_at, next_proactive_kind FROM users WHERE user_id = 1"
        )
    assert row["next_proactive_at"] is None
    assert row["next_proactive_kind"] is None


@pytest.mark.asyncio
async def test_due_proactive_users_selection_matrix():
    # 1: due; 2: future slot; 3: banned; 4: no timezone; 5: no slot
    for uid in (1, 2, 3, 4, 5):
        await db.ensure_user(uid, f"u{uid}", f"U{uid}")
    async with db.pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET timezone = 'Europe/Moscow', "
            "next_proactive_at = NOW() - INTERVAL '1 minute', "
            "next_proactive_kind = 'morning' WHERE user_id IN (1, 2, 3)"
        )
        await conn.execute(
            "UPDATE users SET next_proactive_at = NOW() + INTERVAL '1 hour' WHERE user_id = 2"
        )
        await conn.execute("UPDATE users SET is_banned = TRUE WHERE user_id = 3")
        await conn.execute(
            "UPDATE users SET next_proactive_at = NOW() - INTERVAL '1 minute', "
            "next_proactive_kind = 'morning' WHERE user_id = 4"  # timezone stays NULL
        )
        await conn.execute("UPDATE users SET timezone = 'Europe/Moscow' WHERE user_id = 5")

    due = await db.due_proactive_users()
    assert [u["user_id"] for u in due] == [1]
    assert due[0]["timezone"] == "Europe/Moscow"
    assert due[0]["next_proactive_kind"] == "morning"


@pytest.mark.asyncio
async def test_unscheduled_users_with_timezone():
    await db.ensure_user(1, "a", "A")  # tz, no slot → selected
    await db.ensure_user(2, "b", "B")  # no tz → not selected
    await db.ensure_user(3, "c", "C")  # tz + slot → not selected
    await db.set_timezone(1, "Europe/Moscow")
    await db.set_timezone(3, "Europe/Moscow")
    async with db.pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET next_proactive_at = NOW() + INTERVAL '1 hour', "
            "next_proactive_kind = 'morning' WHERE user_id = 3"
        )
    rows = await db.unscheduled_users_with_timezone()
    assert [r["user_id"] for r in rows] == [1]


@pytest.mark.asyncio
async def test_last_user_message_at_ignores_assistant():
    await db.ensure_user(1, "a", "A")
    assert await db.last_user_message_at(1) is None
    await db.add_message(1, "assistant", "я написал первым")
    assert await db.last_user_message_at(1) is None
    await db.add_message(1, "user", "привет")
    assert await db.last_user_message_at(1) is not None


@pytest.mark.asyncio
async def test_reset_user_preserves_timezone_and_slot():
    await db.ensure_user(1, "a", "A")
    await db.set_timezone(1, "Europe/Moscow")
    async with db.pool().acquire() as conn:
        await conn.execute(
            "UPDATE users SET next_proactive_at = NOW() + INTERVAL '1 hour', "
            "next_proactive_kind = 'morning' WHERE user_id = 1"
        )
    await db.reset_user(1)
    async with db.pool().acquire() as conn:
        row = await conn.fetchrow(
            "SELECT timezone, next_proactive_at FROM users WHERE user_id = 1"
        )
    assert row["timezone"] == "Europe/Moscow"
    assert row["next_proactive_at"] is not None
