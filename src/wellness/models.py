"""Wellness check-ins: a scheduled general-wellbeing template and its reply state.

One row is one check-in to one patient. It is `scheduled` with a time, `sent`
once the approved template has gone out, and `replied` once the patient answers
(their reply becomes a staff escalation, never a generated message). `cancelled`
is a staff withdrawal before it is sent.

No patient facts live in the outbound message -- the check-in template carries
only the clinic's own display name -- so the generator/evaluator pipeline is
deliberately not involved (ADR-06), and there is nothing here to put through the
provenance stage.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.core.db import Base, string_enum


class WellnessStatus(StrEnum):
    """Where a check-in is in its life.

    `scheduled` is waiting for its time and the patient's live consent; `sent`
    has gone out as the approved template; `replied` means the patient answered
    (`replied_at` is their latest reply) and staff have a case for it;
    `cancelled` is a staff withdrawal before sending.
    """

    SCHEDULED = "scheduled"
    SENT = "sent"
    REPLIED = "replied"
    CANCELLED = "cancelled"


class WellnessCheckin(Base):
    """A scheduled general-wellbeing check-in to one patient."""

    __tablename__ = "wellness_checkins"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_wellness_checkins_clinic_id_patient_id_patients",
        ),
        Index("ix_wellness_checkins_clinic_id", "clinic_id"),
        Index("ix_wellness_checkins_patient_id", "patient_id"),
        # The dispatch sweep reads scheduled check-ins whose time has come.
        Index("ix_wellness_checkins_due", "clinic_id", "status", "scheduled_for"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    patient_id: Mapped[uuid.UUID] = mapped_column()
    scheduled_for: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    replied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[WellnessStatus] = mapped_column(
        string_enum(WellnessStatus, "status_valid"), server_default=WellnessStatus.SCHEDULED
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
