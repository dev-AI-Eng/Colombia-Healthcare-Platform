"""Surgical scheduling: operating rooms, surgeries, approvals and checklists.

ADR-12: surgical scheduling is its own bounded module that reuses the core
scheduling primitives rather than being bolted onto outpatient appointments. The
primitive it reuses is ADR-16's exclusion constraint. An outpatient appointment
is exclusive per doctor; a surgery is exclusive per *resource* -- the room, the
anaesthesiologist, the surgeon and the patient -- so this module carries an exclusion
constraint for each, with the same shape as `appointments`' one. A constraint compares a
column with itself, so one more, over `surgery_doctors`, is what stops a doctor being
the surgeon in one room and the anaesthesiologist in another. The architecture is
explicit that M6's conflicts must be "structurally impossible rather than
validated in the interface", which is exactly what the database constraint buys
and application validation does not.

A surgery is `requested` with no room, anaesthesiologist or time: that is the
waitlist. It becomes `scheduled` when a room, an anaesthesiologist and a time
are assigned, which is the first point a resource can clash, so the exclusion
constraints apply only from `scheduled` onward (the `active` statuses). Both
approvals and a complete supplies checklist are required before it may be
`confirmed`; that gate lives in the service, because "both approvals recorded"
is a question about rows, not about overlap.

Half-open [start, end) `during`, like `appointments`, so back-to-back surgeries
in one room do not read as overlapping.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Final

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSTZRANGE, ExcludeConstraint, Range
from sqlalchemy.orm import Mapped, mapped_column

from src.core.db import Base, string_enum


class SurgeryStatus(StrEnum):
    """Where a surgery is in its life.

    `requested` is the waitlist: no room, anaesthesiologist or time yet.
    `scheduled` holds a room, an anaesthesiologist and a time, so from here the
    exclusion constraints bind. `confirmed` has both approvals and a complete
    checklist. `completed` and `cancelled` free the resources.
    """

    REQUESTED = "requested"
    SCHEDULED = "scheduled"
    CONFIRMED = "confirmed"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class SurgeryPriority(StrEnum):
    """Clinical priority, and the only thing that lets a surgery run at night.

    The PDF says "FIFO waitlist per specialty"; the architecture note (§ roadmap)
    overrides a strict FIFO because it would place an urgent case behind a
    routine one, and requires clinical priority first, arrival time second.
    `emergency` is also the only priority a night-shift booking may carry.
    """

    EMERGENCY = "emergency"
    URGENT = "urgent"
    ROUTINE = "routine"


class ApprovalRole(StrEnum):
    """The two sign-offs a surgery needs before it can be confirmed."""

    SURGEON = "surgeon"
    ANESTHESIOLOGIST = "anesthesiologist"


#: Statuses in which a surgery occupies its room, anaesthesiologist and surgeon
#: for a time span, so the exclusion constraints count the row.
ACTIVE_STATUSES: Final = (SurgeryStatus.SCHEDULED, SurgeryStatus.CONFIRMED)
_ACTIVE_SQL: Final = "('scheduled', 'confirmed')"


class OperatingRoom(Base):
    """A theatre a surgery can be booked into. The clinic has seven (PDF M6)."""

    __tablename__ = "operating_rooms"
    __table_args__ = (
        # Lets a surgery's (clinic_id, room_id) reference the room's own clinic,
        # so the database refuses a room from another clinic (QA finding 4).
        UniqueConstraint("clinic_id", "id", name="uq_operating_rooms_clinic_id_id"),
        UniqueConstraint("clinic_id", "name", name="uq_operating_rooms_clinic_id_name"),
        Index("ix_operating_rooms_clinic_id", "clinic_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    name: Mapped[str] = mapped_column(String(80))
    active: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Anesthesiologist(Base):
    """A doctor on the clinic's anaesthesiologist roster.

    Automatic assignment (PDF M6) chooses from this roster, never from doctors at
    large: a surgeon is not an anaesthesiologist. Kept as its own row rather than
    a flag on `doctors` so the surgical module owns its roster and does not reach
    into the registry's table.
    """

    __tablename__ = "anesthesiologists"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "doctor_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_anesthesiologists_clinic_id_doctor_id_doctors",
        ),
        UniqueConstraint("clinic_id", "doctor_id", name="uq_anesthesiologists_clinic_id_doctor_id"),
        Index("ix_anesthesiologists_clinic_id", "clinic_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    doctor_id: Mapped[uuid.UUID] = mapped_column()
    active: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Surgery(Base):
    """One surgical case, from waitlist request through to completion."""

    __tablename__ = "surgeries"
    __table_args__ = (
        # Approvals and checklist lines reference (clinic_id, id), so the clinic
        # travels into those rows too (QA finding 4); that needs this unique key.
        UniqueConstraint("clinic_id", "id", name="uq_surgeries_clinic_id_id"),
        # Every reference carries the clinic, so none can point into another's
        # rows (QA finding 4): the composite keys resolve against the referenced
        # row's own clinic_id.
        ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_surgeries_clinic_id_patient_id_patients",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "surgeon_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_surgeries_clinic_id_surgeon_id_doctors",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "anesthesiologist_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_surgeries_clinic_id_anesthesiologist_id_doctors",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "room_id"],
            ["app.operating_rooms.clinic_id", "app.operating_rooms.id"],
            name="fk_surgeries_clinic_id_room_id_operating_rooms",
        ),
        # Exit criterion: room and anaesthesiologist conflicts are structurally
        # impossible. The surgeon cannot be in two theatres at once either. One
        # constraint per resource, each skipping rows where the resource or the
        # time is still unset (a waitlisted request) and rows no longer active.
        ExcludeConstraint(
            ("room_id", "="),
            ("during", "&&"),
            name="no_overlapping_room",
            using="gist",
            where=text(f"room_id IS NOT NULL AND status IN {_ACTIVE_SQL}"),
        ),
        ExcludeConstraint(
            ("anesthesiologist_id", "="),
            ("during", "&&"),
            name="no_overlapping_anesthesiologist",
            using="gist",
            where=text(f"anesthesiologist_id IS NOT NULL AND status IN {_ACTIVE_SQL}"),
        ),
        ExcludeConstraint(
            ("surgeon_id", "="),
            ("during", "&&"),
            name="no_overlapping_surgeon",
            using="gist",
            where=text(f"during IS NOT NULL AND status IN {_ACTIVE_SQL}"),
        ),
        ExcludeConstraint(
            ("patient_id", "="),
            ("during", "&&"),
            name="no_overlapping_patient",
            using="gist",
            where=text(f"during IS NOT NULL AND status IN {_ACTIVE_SQL}"),
        ),
        # Two approvals by one person would not be two.
        CheckConstraint(
            "surgeon_id <> anesthesiologist_id", name="surgeon_is_not_anesthesiologist"
        ),
        # A scheduled or confirmed surgery must hold all three resources and a
        # time; a requested one holds none. This keeps the two states honest and
        # lets the exclusion predicates trust that an active row has a `during`.
        CheckConstraint(
            "status NOT IN ('scheduled', 'confirmed') "
            "OR (room_id IS NOT NULL AND anesthesiologist_id IS NOT NULL AND during IS NOT NULL)",
            name="scheduled_has_resources",
        ),
        CheckConstraint(
            "during IS NULL "
            "OR (NOT isempty(during) AND NOT lower_inf(during) AND NOT upper_inf(during))",
            name="during_bounded",
        ),
        Index("ix_surgeries_patient_id", "patient_id"),
        Index("ix_surgeries_clinic_id_waitlist", "clinic_id", "status", "requested_at"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    patient_id: Mapped[uuid.UUID] = mapped_column()
    surgeon_id: Mapped[uuid.UUID] = mapped_column()
    # The procedure's specialty, which the waitlist is ordered within.
    specialty: Mapped[str] = mapped_column(String(100))
    priority: Mapped[SurgeryPriority] = mapped_column(
        string_enum(SurgeryPriority, "priority_valid")
    )
    # Null until scheduled off the waitlist.
    anesthesiologist_id: Mapped[uuid.UUID | None] = mapped_column()
    room_id: Mapped[uuid.UUID | None] = mapped_column()
    during: Mapped[Range[datetime] | None] = mapped_column(TSTZRANGE)
    status: Mapped[SurgeryStatus] = mapped_column(
        string_enum(SurgeryStatus, "status_valid"), server_default=SurgeryStatus.REQUESTED.value
    )
    # When the case joined the waitlist; the second ordering key after priority.
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SurgeryDoctor(Base):
    """A doctor of an active surgery, in either role: what one exclusion constraint can compare.

    Written only by the trigger `surgery_doctors_follow` (migration 0035). The runtime role
    reads it and cannot write it.
    """

    __tablename__ = "surgery_doctors"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "surgery_id"],
            ["app.surgeries.clinic_id", "app.surgeries.id"],
            name="fk_surgery_doctors_clinic_id_surgery_id_surgeries",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "doctor_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_surgery_doctors_clinic_id_doctor_id_doctors",
        ),
        ExcludeConstraint(
            ("doctor_id", "="), ("during", "&&"), name="no_overlapping_doctor", using="gist"
        ),
        Index("ix_surgery_doctors_clinic_id", "clinic_id"),
        {"schema": "app"},
    )

    surgery_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    doctor_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    during: Mapped[Range[datetime]] = mapped_column(TSTZRANGE)


class SurgeryApproval(Base):
    """One role's sign-off on a surgery. Both roles are needed to confirm."""

    __tablename__ = "surgery_approvals"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "surgery_id"],
            ["app.surgeries.clinic_id", "app.surgeries.id"],
            name="fk_surgery_approvals_clinic_id_surgery_id_surgeries",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "approver_doctor_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_surgery_approvals_clinic_id_approver_doctor_id_doctors",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "approved_by"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_surgery_approvals_clinic_id_approved_by_users",
        ),
        # Two approvals are two accounts, whatever doctor each is linked to by then.
        UniqueConstraint(
            "surgery_id", "approved_by", name="uq_surgery_approvals_surgery_id_approved_by"
        ),
        # Each role approves a given surgery at most once; a second call updates
        # nothing rather than stacking rows.
        UniqueConstraint("surgery_id", "role", name="uq_surgery_approvals_surgery_id_role"),
        Index("ix_surgery_approvals_clinic_id", "clinic_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    surgery_id: Mapped[uuid.UUID] = mapped_column()
    role: Mapped[ApprovalRole] = mapped_column(string_enum(ApprovalRole, "role_valid"))
    approver_doctor_id: Mapped[uuid.UUID] = mapped_column()
    #: The doctor's own account. Null in an approval that somebody else recorded, before
    #: migration 0037: it does not count.
    approved_by: Mapped[uuid.UUID | None] = mapped_column()
    approved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class SurgerySupply(Base):
    """One line of a surgery's supplies/equipment checklist.

    Every line must be `checked` before the surgery can be confirmed (PDF M6:
    "checklist enforcement before surgery can be marked ready").
    """

    __tablename__ = "surgery_supplies"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "surgery_id"],
            ["app.surgeries.clinic_id", "app.surgeries.id"],
            name="fk_surgery_supplies_clinic_id_surgery_id_surgeries",
            ondelete="CASCADE",
        ),
        UniqueConstraint("surgery_id", "item", name="uq_surgery_supplies_surgery_id_item"),
        Index("ix_surgery_supplies_clinic_id", "clinic_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    surgery_id: Mapped[uuid.UUID] = mapped_column()
    item: Mapped[str] = mapped_column(String(120))
    checked: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
