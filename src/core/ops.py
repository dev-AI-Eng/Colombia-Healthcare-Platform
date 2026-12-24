"""What the monitoring counts and remembers (src/workers/monitor.py).

In `core` because every context may import it: the conversation reports a refused draft, the
channel layer a failed send, the API an unhandled error, and none of them knows who watches.

An event is a word and a time. Nothing about a patient or a clinic goes in here.

Counting never costs the caller what it counts. Both functions below log their own failure and
swallow it, and they are the only place that does. Which one to call is the caller's choice:
`signal` when what is counted is part of the caller's transaction and should vanish with it,
`signal_apart` when there is no such transaction, or it has already been lost.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from enum import StrEnum
from typing import Final

from sqlalchemy import BigInteger, DateTime, Identity, Index, String, func, insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from src.core.db import Base, get_sessionmaker
from src.core.logging import get_logger

log = get_logger(__name__)

#: How long `signal_apart` may keep its caller waiting when the database does not answer.
SIGNAL_SECONDS: Final = 2.0


class Signal(StrEnum):
    #: The evaluator read a draft and refused it, or could not be reached.
    EVALUATOR_REJECTION = "evaluator_rejection"
    #: The evaluator read a draft and let it through. The rate needs both.
    EVALUATOR_APPROVAL = "evaluator_approval"
    #: A voice note whose transcript could not be trusted.
    VOICE_UNCERTAIN = "voice_uncertain"
    VOICE_UNDERSTOOD = "voice_understood"
    #: A message a provider did not take.
    SEND_FAILED = "send_failed"
    UNHANDLED_ERROR = "unhandled_error"


class OpsEvent(Base):
    __tablename__ = "events"
    __table_args__ = (Index("ix_events_name_occurred_at", "name", "occurred_at"), {"schema": "ops"})

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(40))
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class OpsAlert(Base):
    """An alarm that is sounding. The row goes when the check passes again and whoever was
    told of the alarm has been told of that."""

    __tablename__ = "alerts"
    __table_args__ = ({"schema": "ops"},)

    name: Mapped[str] = mapped_column(String(40), primary_key=True)
    detail: Mapped[str] = mapped_column(String(300))
    since: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Null when no address is configured or the mail did not go out: tried again next time.
    last_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


async def signal(session: AsyncSession, name: Signal) -> None:
    """Count one in the caller's transaction: if that rolls back, it is not counted."""
    # First, and outside the `try`: opening a savepoint flushes whatever the caller has
    # pending, and an error in that is the caller's to hear about.
    await session.flush()
    try:
        # A savepoint, because in PostgreSQL one failed statement ends the whole transaction.
        async with session.begin_nested():
            await session.execute(insert(OpsEvent).values(name=name.value))
    except SQLAlchemyError as error:
        log.warning("ops.signal_failed", signal=name.value, error_type=type(error).__name__)


async def signal_apart(name: Signal) -> None:
    """Count one in a short transaction of its own. Never raises, whatever goes wrong."""
    try:
        async with (
            asyncio.timeout(SIGNAL_SECONDS),
            get_sessionmaker()() as session,
            session.begin(),
        ):
            await session.execute(insert(OpsEvent).values(name=name.value))
    except Exception as error:
        log.warning("ops.signal_failed", signal=name.value, error_type=type(error).__name__)
