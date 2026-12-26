"""Doctor availability and appointments.

Availability is stored as weekly rules plus dated exceptions, never as
precomputed slots (PDF M2: "real doctor availability model, not fixed slots").

Double-booking is prevented by the database (ADR-16). The initial migration adds
an exclusion constraint on `appointments` that rejects two rows for the same
doctor whose `during` ranges overlap while both are in an active status.

A slot hold (ADR-17) is an appointment row with status `hold` and an
`expires_at`. Holds and bookings therefore share the one exclusion constraint,
so a hold blocks a booking and a booking blocks a hold.

When several transactions insert conflicting rows at the same time, the losers
fail with `exclusion_violation` (SQLSTATE 23P01) or, because the inserts wait on
each other, `deadlock_detected` (40P01). Booking code must treat both as a lost
race for the slot. tests/integration/test_constraints.py exercises this.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, time
from enum import StrEnum
from typing import Any, Final

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    SmallInteger,
    String,
    Time,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSTZRANGE, ExcludeConstraint, Range
from sqlalchemy.orm import Mapped, mapped_column

from src.core.crypto import EncryptedString
from src.core.db import Base, string_enum
from src.scheduling.availability import Exception_, Rule


class AppointmentStatus(StrEnum):
    HOLD = "hold"
    SCHEDULED = "scheduled"
    CONFIRMED = "confirmed"
    CHECKED_IN = "checked_in"
    COMPLETED = "completed"
    NO_SHOW = "no_show"
    CANCELLED = "cancelled"
    RESCHEDULED = "rescheduled"


# Statuses that occupy the doctor's time and so take part in the overlap constraint.
ACTIVE_STATUSES: tuple[AppointmentStatus, ...] = (
    AppointmentStatus.HOLD,
    AppointmentStatus.SCHEDULED,
    AppointmentStatus.CONFIRMED,
    AppointmentStatus.CHECKED_IN,
)
_ACTIVE_SQL = "(" + ", ".join(f"'{status.value}'" for status in ACTIVE_STATUSES) + ")"


class Sensitivity(StrEnum):
    NORMAL = "normal"
    # Reserved for ADR-18: a second identity factor before disclosing details.
    HIGH = "high"


class ExceptionKind(StrEnum):
    UNAVAILABLE = "unavailable"
    EXTRA_HOURS = "extra_hours"


class AppointmentType(Base):
    __tablename__ = "appointment_types"
    __table_args__ = (
        # See the registry models: the target for 0009's composite key.
        UniqueConstraint("clinic_id", "id", name="uq_appointment_types_clinic_id_id"),
        CheckConstraint("duration_minutes > 0", name="duration_positive"),
        CheckConstraint("buffer_minutes >= 0", name="buffer_non_negative"),
        Index("ix_appointment_types_clinic_id", "clinic_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    name: Mapped[str] = mapped_column(String(100))
    duration_minutes: Mapped[int] = mapped_column(Integer)
    buffer_minutes: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    sensitivity: Mapped[Sensitivity] = mapped_column(
        string_enum(Sensitivity, "sensitivity_valid"), server_default=Sensitivity.NORMAL.value
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


#: What a clinic starts with beside its general consultation: name and usual minutes, each
#: longer than it, because an import books against the shortest one the clinic has. The
#: client's example is the first one; the operator adds others (`manage add-appointment-type`).
COMMON_APPOINTMENT_TYPES: Final = (
    ("Cita con especialista", 30),
    ("Cita de primera vez", 40),
    ("Cita de control", 30),
    ("Procedimiento menor", 60),
)


class AvailabilityRule(Base):
    """A recurring weekly window during which a doctor sees patients."""

    __tablename__ = "availability_rules"
    __table_args__ = (
        CheckConstraint("weekday BETWEEN 0 AND 6", name="weekday_range"),
        CheckConstraint("end_time > start_time", name="time_window_ordered"),
        CheckConstraint(
            "valid_until IS NULL OR valid_until >= valid_from", name="validity_ordered"
        ),
        Index("ix_availability_rules_doctor_id", "doctor_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.doctors.id"))
    location_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.locations.id"))
    weekday: Mapped[int] = mapped_column(SmallInteger)  # 0 = Monday, as in date.weekday()
    start_time: Mapped[time] = mapped_column(Time)
    end_time: Mapped[time] = mapped_column(Time)
    valid_from: Mapped[date] = mapped_column(Date)
    valid_until: Mapped[date | None] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    def rule(self) -> Rule:
        """This row as `availability` computes with it."""
        return Rule(
            weekday=self.weekday,
            start=self.start_time,
            end=self.end_time,
            valid_from=self.valid_from,
            valid_until=self.valid_until,
        )


class AvailabilityException(Base):
    """A dated change to a doctor's availability.

    `unavailable` with no times blocks the whole day; with times it blocks that
    window. `extra_hours` always has times and adds a window.
    """

    __tablename__ = "availability_exceptions"
    __table_args__ = (
        CheckConstraint("(start_time IS NULL) = (end_time IS NULL)", name="times_paired"),
        CheckConstraint("start_time IS NULL OR end_time > start_time", name="time_window_ordered"),
        CheckConstraint(
            "kind <> 'extra_hours' OR start_time IS NOT NULL", name="extra_hours_has_times"
        ),
        Index("ix_availability_exceptions_doctor_id_on_date", "doctor_id", "on_date"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.doctors.id"))
    on_date: Mapped[date] = mapped_column(Date)
    kind: Mapped[ExceptionKind] = mapped_column(string_enum(ExceptionKind, "kind_valid"))
    start_time: Mapped[time | None] = mapped_column(Time)
    end_time: Mapped[time | None] = mapped_column(Time)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    def exception(self) -> Exception_:
        """This row as `availability` computes with it."""
        return Exception_(
            on_date=self.on_date, kind=str(self.kind), start=self.start_time, end=self.end_time
        )


class Menu(StrEnum):
    """Which numbered message a patient is answering: the same digit means something
    different under each."""

    #: Sent as soon as the appointment is in the system: attend, cannot, reschedule.
    FIRST = "first"
    #: 48 and 24 hours ahead: attend, cancel.
    REMINDER = "reminder"
    #: The list of dates offered to move the appointment.
    OFFER = "offer"


class Appointment(Base):
    __tablename__ = "appointments"
    __table_args__ = (
        # QA finding 4: an id-only foreign key proves the row exists,
        # not that it belongs to this clinic. Demonstrated, not theorised --
        # an appointment in clinic A referencing clinic B's doctor was
        # accepted. Row-level security compares the row's own clinic_id,
        # never what it points at, so the key carries the clinic.
        ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_appointments_clinic_id_patient_id_patients",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "doctor_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_appointments_clinic_id_doctor_id_doctors",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "location_id"],
            ["app.locations.clinic_id", "app.locations.id"],
            name="fk_appointments_clinic_id_location_id_locations",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "appointment_type_id"],
            ["app.appointment_types.clinic_id", "app.appointment_types.id"],
            name="fk_appointments_clinic_id_appointment_type_id_appointment_types",
        ),
        ExcludeConstraint(
            ("doctor_id", "="),
            ("during", "&&"),
            name="no_overlapping_active_appointments",
            using="gist",
            where=text(f"status IN {_ACTIVE_SQL}"),
        ),
        CheckConstraint(
            "NOT isempty(during) AND NOT lower_inf(during) AND NOT upper_inf(during)",
            name="during_bounded",
        ),
        CheckConstraint(
            "(status = 'hold') = (expires_at IS NOT NULL)", name="expiry_only_for_holds"
        ),
        Index(
            "uq_appointments_clinic_id_external_ref",
            "clinic_id",
            "external_ref",
            unique=True,
            postgresql_where=text("external_ref IS NOT NULL"),
        ),
        Index("ix_appointments_patient_id", "patient_id"),
        Index("ix_appointments_clinic_id_start", "clinic_id", func.lower(text("during"))),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    patient_id: Mapped[uuid.UUID] = mapped_column()
    doctor_id: Mapped[uuid.UUID] = mapped_column()
    location_id: Mapped[uuid.UUID] = mapped_column()
    appointment_type_id: Mapped[uuid.UUID] = mapped_column()
    # Half-open [start, end) interval, so back-to-back appointments do not overlap.
    during: Mapped[Range[datetime]] = mapped_column(TSTZRANGE)
    status: Mapped[AppointmentStatus] = mapped_column(
        string_enum(AppointmentStatus, "status_valid")
    )
    # Set exactly when status is `hold`; enforced by a CHECK constraint.
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Lets a retried request create at most one appointment.
    idempotency_key: Mapped[str | None] = mapped_column(String(120), unique=True)
    # Fields the clinic's own export carries (migration 0005).
    consultation_type: Mapped[str | None] = mapped_column(String(40))
    source: Mapped[str | None] = mapped_column(String(60))
    cancellation_reason: Mapped[str | None] = mapped_column(String(200))
    # The client's files model a reschedule as cancelling one row and creating
    # another that points back at it, so the link is an appointment, not a status.
    rescheduled_from_appointment_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("app.appointments.id")
    )
    preferred_channel: Mapped[str | None] = mapped_column(String(30))
    reminder_48h_sent: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    reminder_24h_sent: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    # M4's no-reply ladder (`workers.no_response`). When the last reminder went out, when the
    # patient last wrote while this appointment was upcoming, and when the SMS or email
    # fallback went out. A reply after the reminder stops the ladder; silence moves it on.
    reminded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    patient_replied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    fallback_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When the conversation asked "do you want to cancel?" and has not been answered: the trace
    # that lets the next reply be read as yes or no. Cleared on any answer, ignored after ten minutes.
    cancel_asked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The first message, and the last numbered menu sent about this appointment (migration 0018).
    # `menu_misses` counts the answers in a row that were not one of its options; it is null
    # when no menu awaits an answer, which is what keeps "gracias" after a confirmation from
    # being answered with a warning.
    first_message_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_menu: Mapped[Menu | None] = mapped_column(string_enum(Menu, "last_menu_valid"))
    menu_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    menu_misses: Mapped[int | None] = mapped_column(SmallInteger)
    # M4, ADR-14: when the consultation actually happened, as against when it
    # was booked. Recorded only when staff or the doctor press Check-in, Start
    # or End -- Rev3 is explicit that "the system cannot detect on its own when
    # a consultation starts or ends", so each of these is null until a person
    # says otherwise. Reports show their coverage rather than assuming it:
    # punctuality computed from a tenth of the rows is a number that misleads.
    checked_in_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    external_ref: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EscalationReason(StrEnum):
    """Why the system handed a patient to a human.

    A closed set, because an escalation queue sorted by free-form text is a
    queue nobody triages. M2 raises two: `no_acceptable_slot` when no slot the
    patient can take exists, and `attendance_unrecorded` when a past
    appointment has no outcome against it. The rest are declared here so M3's
    conversation graph writes into the same table rather than inventing a
    second one.
    """

    NO_ACCEPTABLE_SLOT = "no_acceptable_slot"
    #: A past appointment nobody marked attended, completed or missed. The
    #: system cannot tell which: it only knows the question was never answered.
    ATTENDANCE_UNRECORDED = "attendance_unrecorded"
    MISSING_CONSENT = "missing_consent"
    UNRECOGNISED_SENDER = "unrecognised_sender"
    CLINICAL_CONCERN = "clinical_concern"
    EVALUATOR_EXHAUSTED = "evaluator_exhausted"
    PATIENT_ASKED_FOR_A_HUMAN = "patient_asked_for_a_human"
    #: The patient answered neither the reminder nor its SMS or email fallback (M4).
    NO_RESPONSE = "no_response"
    #: The patient answered, but never with one of the options: three replies in a row that
    #: were not on the menu, or a list of dates left without a choice (M4).
    NO_VALID_ANSWER = "no_valid_answer"
    #: A patient replied to a wellness check-in. Every such reply reaches a human, who
    #: answers it; the system sends only a fixed acknowledgment, never a generated reply (M7).
    WELLNESS_REPLY = "wellness_reply"


class EscalationStatus(StrEnum):
    OPEN = "open"
    RESOLVED = "resolved"


class Escalation(Base):
    """One thing a human has to deal with.

    Raised when the system reaches a state it must not resolve on its own.
    Scheduling raises exactly one kind -- no slot the patient can accept --
    and that is PDF criterion 2 for M2: the fallback has to produce a record
    staff can act on, not a silent dead end.

    `detail_es` is Spanish because a receptionist reads it. `context` carries
    whatever the raising code knows in machine-readable form, so a later
    screen can show the search that failed without re-running it.
    """

    __tablename__ = "escalations"
    __table_args__ = (
        Index("ix_escalations_clinic_id_status", "clinic_id", "status"),
        # QA finding 10: the attendance sweep read the existing escalations and
        # then inserted for the rest, so two overlapping sweeps could both see
        # "none" and both insert. Enforced here rather than checked in Python,
        # because a check-then-insert has a window and a constraint does not.
        # Partial: the rule is specific to this reason, and a patient may
        # legitimately have several escalations of other kinds.
        Index(
            "uq_escalations_attendance_per_appointment",
            "clinic_id",
            "appointment_id",
            unique=True,
            postgresql_where=text(
                "reason = 'attendance_unrecorded' AND appointment_id IS NOT NULL"
            ),
        ),
        ForeignKeyConstraint(
            ["clinic_id", "resolved_by"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_escalations_clinic_id_resolved_by_users",
        ),
        # The same rule for the no-reply ladder: one case per appointment, decided by the
        # database, so two workers climbing at once raise one case and not two.
        Index(
            "uq_escalations_no_response_per_appointment",
            "clinic_id",
            "appointment_id",
            unique=True,
            postgresql_where=text("reason = 'no_response' AND appointment_id IS NOT NULL"),
        ),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    # Null when the sender could not be identified, which is itself a reason.
    patient_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("app.patients.id"))
    appointment_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("app.appointments.id"))
    reason: Mapped[EscalationReason] = mapped_column(string_enum(EscalationReason, "reason_valid"))
    status: Mapped[EscalationStatus] = mapped_column(
        string_enum(EscalationStatus, "status_valid"), server_default=EscalationStatus.OPEN.value
    )
    detail_es: Mapped[str] = mapped_column(String(500))
    context: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    # What the patient wrote, when the case is their answer to a wellness check-in. Encrypted:
    # it may say how they are. Never put patient text in `context`, which is not.
    patient_reply: Mapped[str | None] = mapped_column(EncryptedString)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # What was done about it, and by whom. Null on cases closed before accounts existed.
    # Encrypted: free text about one patient.
    resolution_note: Mapped[str | None] = mapped_column(EncryptedString)
    resolved_by: Mapped[uuid.UUID | None] = mapped_column()


class AppointmentEventKind(StrEnum):
    """What happened to an appointment, as a thing that happened.

    ADR-14: management reporting is computed from these rather than from
    current status, because status alone loses the history. An appointment
    rescheduled twice and then attended reads as `completed` today, and no
    report built on that can tell you it was rescheduled at all -- which is
    exactly the number a manager wants.

    `OFFERED` is the one that is not a status change. Rev3 names it explicitly
    in the funnel, and it is the denominator of the only metric that measures
    the bot rather than the clinic: slots proposed against slots accepted.
    """

    OFFERED = "offered"
    CONFIRMED = "confirmed"
    RESCHEDULED = "rescheduled"
    CANCELLED = "cancelled"
    CHECKED_IN = "checked_in"
    STARTED = "started"
    COMPLETED = "completed"
    NO_SHOW = "no_show"
    #: Made in the dashboard. An imported appointment has no event for being made: its
    #: import is what the log records.
    BOOKED = "booked"


class CancelledBy(StrEnum):
    """On whose side a cancellation came from (the client's doctor report).

    Not the same as `actor`, which is who pressed the button: a receptionist
    cancelling because the doctor is ill is actor `staff` and cancelled by
    `doctor`. A patient cancelling through the agent is `patient` on both.
    """

    PATIENT = "patient"
    DOCTOR = "doctor"
    CLINIC = "clinic"


class AppointmentEvent(Base):
    """One thing that happened to one appointment. Append-only.

    Written in the same transaction as the change it records (ADR-14), so a
    booking that commits without its event is impossible rather than unlikely:
    the two share a transaction and either both land or neither does.

    Nothing updates or deletes a row here. The migration grants the runtime
    role INSERT and SELECT and nothing else, which is the same reasoning as the
    audit log -- a report whose underlying events can be edited is a report
    that proves nothing.

    `actor` records who caused it, and is deliberately coarse: `patient`,
    `staff` or `system`. A patient cancelling and a receptionist cancelling are
    different facts about the clinic, and the funnel is misleading if they are
    the same row. `actor_user_id` says which member of staff.
    """

    __tablename__ = "appointment_events"
    __table_args__ = (
        Index("ix_appointment_events_clinic_id_occurred_at", "clinic_id", "occurred_at"),
        Index("ix_appointment_events_appointment_id", "appointment_id"),
        ForeignKeyConstraint(
            ["clinic_id", "actor_user_id"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_appointment_events_clinic_id_actor_user_id_users",
        ),
        {"schema": "app"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    appointment_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.appointments.id"))
    # Denormalised from the appointment so the funnel can group by doctor and
    # by site without joining a table whose rows may since have changed: a
    # doctor moved to another sede must not retroactively move their history.
    doctor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.doctors.id"))
    location_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.locations.id"))
    kind: Mapped[AppointmentEventKind] = mapped_column(
        string_enum(AppointmentEventKind, "kind_valid")
    )
    actor: Mapped[str] = mapped_column(String(16))
    # Null unless the actor is staff, and on events from before accounts existed.
    actor_user_id: Mapped[uuid.UUID | None] = mapped_column()
    # Through which door: whatsapp, sms, email, staff_web, simulator or system. Null only
    # for rows written before this column existed; every new event states one.
    channel: Mapped[str | None] = mapped_column(String(16))
    # The clinic's own reason code where there is one, so the funnel can break
    # cancellations down without re-reading the appointment.
    reason: Mapped[str | None] = mapped_column(String(200))
    # Cancellations only: patient, doctor or clinic. Null on every other kind, and on a
    # staff cancellation that did not say, which the doctor report shows as "not stated"
    # rather than guessing a side.
    cancelled_by: Mapped[CancelledBy | None] = mapped_column(
        string_enum(CancelledBy, "cancelled_by_valid")
    )
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class OfferRound(Base):
    """One round of dates offered to move one appointment (M3 reschedule).

    The conversation's memory between turns. The offered times themselves are
    holds, which are deleted when released and swept when they expire, so they
    cannot answer "which dates did this patient already turn down" or "is this
    the second round" by the time the patient replies. A row here can.
    """

    __tablename__ = "offer_rounds"
    __table_args__ = (
        Index("ix_offer_rounds_clinic_id_appointment_id", "clinic_id", "appointment_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    #: The appointment the offered dates would replace.
    appointment_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.appointments.id"))
    patient_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.patients.id"))
    #: Clinic-local dates, one per offered slot.
    offered_dates: Mapped[list[date]] = mapped_column(ARRAY(Date))
    #: The conversation's clock, not the database's, so a test can construct
    #: "a round offered yesterday".
    offered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
