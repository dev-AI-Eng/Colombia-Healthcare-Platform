"""Whether the audit log is whole: every hash, the newest anchor and the external ones.

    python -m src.audit.check                  # the anchors this server wrote
    python -m src.audit.check --anchors DIR    # a copy taken from the locked bucket

Ends with 1 when something was changed, removed or rewritten. What the dashboard's
"verificar" button asks, for a restored copy and for an auditor without an account.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from src.audit.service import verify_chain
from src.core.db import configure_event_loop_policy, dispose_engine, get_sessionmaker
from src.core.logging import configure_logging


async def check(anchors: Path | None) -> int:
    try:
        async with get_sessionmaker()() as session:
            found = await verify_chain(session, anchor_dir=anchors)
    except ValueError as error:
        print(f"NOT CHECKED: {error}")
        return 1
    finally:
        await dispose_engine()
    print(f"{found.rows_checked} entries, {found.external_anchors} external anchors")
    if found.first_broken_id is not None:
        print(f"CHANGED: entry {found.first_broken_id} is not what was written")
    if found.truncated_after_id is not None:
        print(f"REMOVED: entry {found.truncated_after_id} was witnessed and does not match")
    if found.rewritten_at_id is not None:
        print(f"REWRITTEN: entry {found.rewritten_at_id} differs from its external anchor")
    if found.ends_before_id is not None:
        print(f"MISSING: the log ends before entry {found.ends_before_id}, which was witnessed")
        print("Expected only in a restored copy, for what was written after it (RUNBOOK.md)")
    print("intact" if found.intact else "NOT INTACT")
    return 0 if found.intact else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.audit.check")
    parser.add_argument("--anchors", type=Path)
    args = parser.parse_args(argv)
    configure_logging()
    configure_event_loop_policy()
    return asyncio.run(check(args.anchors))


if __name__ == "__main__":  # pragma: no cover - exercised through `main`
    raise SystemExit(main())
