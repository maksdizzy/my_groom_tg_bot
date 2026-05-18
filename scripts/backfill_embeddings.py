"""One-shot backfill: embed every consecutive (user, assistant) pair that has no chunk yet.

Idempotent: re-running is safe — already-embedded pairs are skipped.
Run inside the bot container: `docker compose exec bot python scripts/backfill_embeddings.py`.
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import db          # noqa: E402
import embeddings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s :: %(message)s")
log = logging.getLogger("backfill")


async def main() -> None:
    await db.init()
    try:
        async with db.pool().acquire() as conn:
            already = await conn.fetch(
                "SELECT first_msg_id, last_msg_id FROM message_embeddings"
            )
            covered: set[int] = set()
            for row in already:
                covered.add(int(row["first_msg_id"]))
                covered.add(int(row["last_msg_id"]))

            rows = await conn.fetch(
                "SELECT id, user_id, role, content FROM messages "
                "WHERE role IN ('user', 'assistant') ORDER BY id ASC"
            )

        pairs: list[tuple[int, int, str, str, int]] = []
        i = 0
        while i < len(rows) - 1:
            a, b = rows[i], rows[i + 1]
            if (
                a["role"] == "user"
                and b["role"] == "assistant"
                and a["user_id"] == b["user_id"]
                and a["id"] not in covered
                and b["id"] not in covered
            ):
                pairs.append((int(a["id"]), int(b["id"]), a["content"], b["content"], int(a["user_id"])))
                i += 2
            else:
                i += 1

        log.info("Found %d pair(s) to backfill", len(pairs))
        if not pairs:
            return

        for first_id, last_id, u_content, a_content, user_id in pairs:
            try:
                chunk, vec = await embeddings.embed_pair(u_content, a_content)
                cid = await db.save_embedding_chunk(user_id, first_id, last_id, chunk, vec)
                log.info("Embedded pair msgs=(%d,%d) user=%d -> chunk_id=%d", first_id, last_id, user_id, cid)
            except Exception as e:
                log.warning("Failed to embed pair (%d,%d): %s", first_id, last_id, e)

        log.info("Backfill done.")
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
