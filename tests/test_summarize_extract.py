"""Unit tests for llm.summarize_and_extract — JSON parsing, fallback, truncation."""
from __future__ import annotations

import pytest

import llm


def test_extract_json_clean():
    out = llm._extract_json('{"a": 1, "b": "x"}')
    assert out == {"a": 1, "b": "x"}


def test_extract_json_with_markdown_fence():
    raw = '```json\n{"a": 1}\n```'
    assert llm._extract_json(raw) == {"a": 1}


def test_extract_json_with_prefix_text():
    raw = 'Here is the JSON:\n{"summary": "ok", "facts": {}}\nthanks'
    out = llm._extract_json(raw)
    assert out == {"summary": "ok", "facts": {}}


def test_extract_json_garbage_returns_none():
    assert llm._extract_json("totally not json") is None


def test_truncate_keeps_short_strings():
    assert llm._truncate("hello", 10) == "hello"


def test_truncate_long_string():
    out = llm._truncate("x" * 100, 10)
    assert len(out) == 10
    assert out.endswith("…")


def test_trim_facts_under_budget_keeps_all():
    facts = {"name": "Maria", "pets": "Murzik"}
    out = llm._trim_facts(facts, 1000)
    assert out == facts


def test_trim_facts_over_budget_drops_least_important():
    facts = {"notes": "x" * 500, "name": "Maria", "work": "designer"}
    out = llm._trim_facts(facts, 100)
    assert "name" in out
    assert "notes" not in out


def test_trim_facts_empty():
    assert llm._trim_facts({}, 1000) == {}


@pytest.mark.asyncio
async def test_summarize_and_extract_happy_path(monkeypatch):
    async def fake_chat(messages, **kw):
        return '{"summary": "Maria грустит после работы", "facts": {"name": "Maria", "work": "designer"}}'

    monkeypatch.setattr(llm, "chat", fake_chat)
    summary, facts = await llm.summarize_and_extract(
        [{"role": "user", "content": "плохой день"}],
        previous_summary="",
        previous_facts={},
    )
    assert "Maria" in summary
    assert facts == {"name": "Maria", "work": "designer"}


@pytest.mark.asyncio
async def test_summarize_and_extract_falls_back_on_bad_json(monkeypatch):
    calls = []

    async def fake_chat(messages, **kw):
        calls.append(messages)
        if len(calls) == 1:
            return "this is not JSON, model went off-script"
        # Second call (fallback _summarize_only) returns plain text
        return "Просто резюме про Марию"

    monkeypatch.setattr(llm, "chat", fake_chat)
    summary, facts = await llm.summarize_and_extract(
        [{"role": "user", "content": "что-то"}],
        previous_summary="старое",
        previous_facts={"name": "Maria"},
    )
    assert "Мари" in summary
    # Facts should be preserved from previous on fallback
    assert facts == {"name": "Maria"}
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_summarize_and_extract_truncates_long_summary(monkeypatch):
    long_summary = "x" * 5000

    async def fake_chat(messages, **kw):
        import json
        return json.dumps({"summary": long_summary, "facts": {}})

    monkeypatch.setattr(llm, "chat", fake_chat)
    summary, _ = await llm.summarize_and_extract([], "", {})

    import config
    assert len(summary) <= config.SUMMARY_MAX_CHARS


@pytest.mark.asyncio
async def test_summarize_and_extract_filters_invalid_fact_values(monkeypatch):
    async def fake_chat(messages, **kw):
        return '{"summary": "x", "facts": {"name": "M", "work": null, "x": "", "ok": "yes"}}'

    monkeypatch.setattr(llm, "chat", fake_chat)
    _, facts = await llm.summarize_and_extract([], "", {})
    assert facts == {"name": "M", "ok": "yes"}
