"""What the channel layer remembers: which provider messages it has already handled."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, DateTime, ForeignKey, Identity, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from src.core.db import Base


class InboundMessage(Base):
    """One provider message id, recorded so a redelivered webhook is handled once.

    Providers deliver at least once: a slow response or a retry sends the same message
    again, and answering it twice would confirm, cancel or move an appointment twice.
    The unique constraint is what makes "handled once" a property of the database
    rather than of the code that remembers to check.

    It deliberately holds **no patient identifier**: not the number, not the text. A
    row says only that this id from this clinic's number arrived, and when. That keeps
    the table outside rule 8's scope, and means a leak of it discloses nothing.
    """

    __tablename__ = "inbound_messages"
    __table_args__ = (
        UniqueConstraint(
            "clinic_id",
            "provider_message_id",
            name="uq_inbound_messages_clinic_id_provider_message_id",
        ),
        {"schema": "app"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    provider_message_id: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(8))
    #: When the provider says the patient sent it.
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
