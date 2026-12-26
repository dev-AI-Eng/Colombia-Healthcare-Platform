"""The telemedicine session record (M9).

A session is layered on top of a confirmed appointment -- it is a channel
extension, not a core scheduling change (the PDF's architectural decision), so it
owns its own table and references the appointment rather than adding a column to
it. One session per appointment (`appointment_id` is unique).

The provider meeting URLs (`patient_url`, `doctor_url`) are `EncryptedString`:
anyone holding a URL can join a real patient's consultation, so they are kept to
the same standard as a cédula. The two tokens are the unguessable secrets inside
our own time-boxed join link; the join route checks the window, so the link is
valid only between `valid_from` and `valid_until`.

ponytail: the bearer tokens are stored as-is (random, 32 bytes of urlsafe
entropy) and matched exactly; hash them if the row store itself ever becomes a
threat. The table is already behind row-level security.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from enum import StrEnum

from sqlalchemy import (
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import Range
from sqlalchemy.orm import Mapped, mapped_column

from src.core.crypto import EncryptedString
from src.core.db import Base, string_enum

#: The time box around the appointment: the link opens this long before the start
#: and closes this long after the end. ponytail: constants; move to clinic
#: settings if clinics need their own grace windows.
_LEAD = timedelta(minutes=15)
_GRACE = timedelta(minutes=30)


def link_window(during: Range[datetime]) -> tuple[datetime, datetime]:
    """When the links of an appointment open and close."""
    if during.lower is None or during.upper is None:
        raise ValueError("an appointment has a start and an end")  # CHECK during_bounded
    return during.lower - _LEAD, during.upper + _GRACE


class TelemedicineStatus(StrEnum):
    """The basic session lifecycle the scheduling data model tracks (PDF scope)."""

    SCHEDULED = "scheduled"
    JOINED = "joined"
    COMPLETED = "completed"


class TelemedicineSession(Base):
    """A video consultation tied to one confirmed appointment."""

    __tablename__ = "telemedicine_sessions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_telemedicine_sessions_clinic_id_patient_id_patients",
        ),
        UniqueConstraint("appointment_id", name="uq_telemedicine_sessions_appointment_id"),
        UniqueConstraint("patient_token", name="uq_telemedicine_sessions_patient_token"),
        UniqueConstraint("doctor_token", name="uq_telemedicine_sessions_doctor_token"),
        Index("ix_telemedicine_sessions_clinic_id", "clinic_id"),
        Index("ix_telemedicine_sessions_patient_id", "patient_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    appointment_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.appointments.id"))
    #: Denormalised from the appointment so every session access attributes to the patient.
    patient_id: Mapped[uuid.UUID] = mapped_column()
    status: Mapped[TelemedicineStatus] = mapped_column(
        string_enum(TelemedicineStatus, "telemedicine_status_valid"),
        server_default=TelemedicineStatus.SCHEDULED,
    )
    #: Which video provider minted the room, e.g. "fake" in dev. The spike's pick.
    provider: Mapped[str] = mapped_column(String(50))
    #: The provider's own room/meeting identifier.
    provider_room: Mapped[str] = mapped_column(String(200))
    #: The provider meeting URLs, encrypted at rest (a join URL is sensitive).
    patient_url: Mapped[str] = mapped_column(EncryptedString)
    doctor_url: Mapped[str] = mapped_column(EncryptedString)
    #: The secrets inside our own time-boxed join link, one per side.
    patient_token: Mapped[str] = mapped_column(String(64))
    doctor_token: Mapped[str] = mapped_column(String(64))
    #: The time box: the link works only between these two instants.
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    valid_until: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    patient_joined_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    doctor_joined_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: When the worker e-mailed each link. Null: not sent, staff hand it over.
    patient_link_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    doctor_link_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
