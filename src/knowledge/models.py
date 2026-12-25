"""The clinic protocol record (M10).

One row is one protocol the clinic wrote for a given topic -- the sentence it
wants added to its confirmations, for example. The content is **clinic text**,
not model text and not patient text: it is held verbatim and gated by
`validator.check_clinic_text` before it is ever rendered, so a protocol that
slipped in medical advice (rule 5) or a fasting instruction is dropped rather
than sent.

`topic` is a closed set, because the conversation picks which protocol to draw
on by the kind of message it is composing (deterministic code, never the
patient's words -- rule 3). One active protocol per `(clinic_id, topic)`, so the
lookup is unambiguous and the message is traceable to exactly one entry
(M10's exit criterion). The set has one member today, `confirmation`, which is
the one message kind that renders a clinic note; later milestones add a topic
when they add a place that renders it.

`content` is not encrypted: it is the clinic's own policy wording, which the
clinic shows every patient, not patient data. It still lives behind row-level
security so one clinic cannot read another's.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from src.core.db import Base, string_enum


class ProtocolTopic(StrEnum):
    """Which message a protocol is drawn on for.

    A closed set so the conversation selects a protocol by the kind of message
    it is composing, not by anything the patient wrote. One member today; a new
    one is added together with a place in the pipeline that renders it.
    """

    #: The clinic's own note ending a confirmation ("recuerde traer su documento").
    CONFIRMATION = "confirmation"


#: A protocol longer than this is cut: it is a line in a WhatsApp message, not a
#: manual. The same ceiling the single settings note had (`appointment_facts`).
MAX_PROTOCOL_CHARS: int = 200


class ClinicProtocol(Base):
    """One clinic-authored protocol for one topic."""

    __tablename__ = "clinic_protocols"
    __table_args__ = (
        # One protocol per topic, so retrieval is unambiguous and a message
        # traces to exactly one entry. `active` toggles whether it is drawn on;
        # retrieval ignores an inactive one, so a clinic turns wording off
        # without deleting it.
        UniqueConstraint("clinic_id", "topic", name="uq_clinic_protocols_clinic_id_topic"),
        Index("ix_clinic_protocols_clinic_id", "clinic_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    topic: Mapped[ProtocolTopic] = mapped_column(
        string_enum(ProtocolTopic, "clinic_protocols_topic_valid")
    )
    #: A short staff-facing label for the entry, so a reviewer can tell two apart.
    title: Mapped[str] = mapped_column(String(120))
    #: The clinic's own wording, verbatim. Gated by `check_clinic_text` before use.
    content: Mapped[str] = mapped_column(String(MAX_PROTOCOL_CHARS))
    #: Whether the protocol is drawn on. Off keeps the row but excludes it from
    #: retrieval, so a clinic can retire wording without deleting it.
    active: Mapped[bool] = mapped_column(Boolean, server_default="true")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
