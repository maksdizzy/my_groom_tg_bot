from __future__ import annotations

import logging

from openai import AsyncOpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

import config

log = logging.getLogger(__name__)

_client = AsyncOpenAI(
    api_key=config.OPENROUTER_API_KEY,
    base_url=config.OPENROUTER_BASE_URL,
)


class EmbeddingError(Exception):
    pass


def _format_pair(user_msg: str, assistant_msg: str) -> str:
    return f"user: {user_msg}\nassistant: {assistant_msg}"


async def embed_text(text: str) -> list[float]:
    text = (text or "").strip()
    if not text:
        raise EmbeddingError("Empty input for embedding")

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    ):
        with attempt:
            resp = await _client.embeddings.create(
                model=config.EMBEDDING_MODEL,
                input=text,
            )
            vec = resp.data[0].embedding
            if len(vec) != config.EMBEDDING_DIMS:
                raise EmbeddingError(
                    f"Expected {config.EMBEDDING_DIMS} dims, got {len(vec)} "
                    f"from {config.EMBEDDING_MODEL}"
                )
            return list(vec)

    raise EmbeddingError("Unreachable")


async def embed_pair(user_msg: str, assistant_msg: str) -> tuple[str, list[float]]:
    chunk = _format_pair(user_msg, assistant_msg)
    vec = await embed_text(chunk)
    return chunk, vec
