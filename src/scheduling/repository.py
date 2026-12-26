"""Queries for appointment types, availability and appointments.

Every function takes the clinic explicitly; row-level security enforces the same
boundary in the database. Appointment results include the patient's name, so
every function returning appointments records one audit entry per appointment
returned, and none of them returns appointments of a soft-deleted patient.
"""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

from sqlalchemy import Select, and_, case, func, literal, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from src.accounts.models import User
from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.core.pagination import PageRequest, PageResult, fetch_page
from src.registry.models import Doctor, Location, Patient
from src.registry.repository import not_deleted
from src.scheduling.models import (
    ACTIVE_STATUSES,
    Appointment,
    AppointmentEvent,
    AppointmentEventKind,
    AppointmentStatus,
    AppointmentType,
    AvailabilityException,
    AvailabilityRule,
    Escalation,
    EscalationStatus,
)

#: How many moves of one appointment its history follows, in each direction.
MAX_MOVES: Final = 20


@dataclass(frozen=True, slots=True)
class Change:
    """One thing that happened to an appointment, and the member of staff who did it."""

    event: AppointmentEvent
    actor_name: str | None


@dataclass(frozen=True, slots=True)
class HistoryEntry(Change):
    """A change, with when the appointment it happened to was for."""

    start: datetime


@dataclass(frozen=True, slots=True)
class AppointmentView:
    """An appointment with the display names of the records it references."""

    appointment: Appointment
    doctor_name: str
    specialty: str
    location_name: str
    appointment_type_name: str
    patient_given_names: str
    patient_family_names: str
    #: Null when nothing has happened to it since the clinic's own file brought it in.
    last_change: Change | None = None


@dataclass(frozen=True, slots=True)
class AppointmentFilter:
    """Which appointments to return. The clinic is required; the rest narrow further."""

    clinic_id: uuid.UUID
    doctor_id: uuid.UUID | None = None
    patient_id: uuid.UUID | None = None
    status: AppointmentStatus | None = None
    starts_from: datetime | None = None  # inclusive
    starts_before: datetime | None = None  # exclusive


def _appointment_view_statement(clinic_id: uuid.UUID) -> Select[Any]:
    return (
        select(
            Appointment,
            Doctor.full_name,
            Doctor.specialty,
            Location.name,
            AppointmentType.name,
            Patient.given_names,
            Patient.family_names,
        )
        .join(Doctor, Doctor.id == Appointment.doctor_id)
        .join(Location, Location.id == Appointment.location_id)
        .join(AppointmentType, AppointmentType.id == Appointment.appointment_type_id)
        .join(Patient, Patient.id == Appointment.patient_id)
        .where(Appointment.clinic_id == clinic_id, Patient.deleted_at.is_(None))
        .order_by(func.lower(Appointment.during), Appointment.id)
    )


def _to_view(row: Any) -> AppointmentView:
    appointment, doctor_name, specialty, location_name, type_name, given, family = row
    return AppointmentView(
        appointment=appointment,
        doctor_name=doctor_name,
        specialty=specialty,
        location_name=location_name,
        appointment_type_name=type_name,
        patient_given_names=given,
        patient_family_names=family,
    )


async def with_last_change(
    session: AsyncSession, *, clinic_id: uuid.UUID, views: Collection[AppointmentView]
) -> list[AppointmentView]:
    """Each appointment with the newest thing that happened to it, in one query for all.

    A move is recorded against the appointment that was moved, so it is looked for there too:
    otherwise the one it created would not say who put it on that date. Dates offered to the
    patient change nothing and are left out.
    """
    if not views:
        return []
    of_this_one = AppointmentEvent.appointment_id == Appointment.id
    made_this_one = and_(
        AppointmentEvent.appointment_id == Appointment.rescheduled_from_appointment_id,
        AppointmentEvent.kind == AppointmentEventKind.RESCHEDULED,
    )
    rows = await session.execute(
        select(Appointment.id, AppointmentEvent, User.full_name)
        .join(AppointmentEvent, or_(of_this_one, made_this_one))
        .outerjoin(User, User.id == AppointmentEvent.actor_user_id)
        .where(
            Appointment.clinic_id == clinic_id,
            Appointment.id.in_([view.appointment.id for view in views]),
            AppointmentEvent.kind != AppointmentEventKind.OFFERED,
        )
        .order_by(Appointment.id, AppointmentEvent.occurred_at.desc(), AppointmentEvent.id.desc())
        .distinct(Appointment.id)
    )
    newest = {about: Change(event, name) for about, event, name in rows}
    return [
        dataclasses.replace(view, last_change=newest.get(view.appointment.id)) for view in views
    ]


async def _record_views(session: AsyncSession, views: list[AppointmentView]) -> None:
    await record_accesses(
        session,
        AccessAction.READ,
        [
            Access(
                resource="appointments",
                resource_id=str(view.appointment.id),
                patient_id=view.appointment.patient_id,
            )
            for view in views
        ],
    )


async def list_appointment_types(
    session: AsyncSession, *, clinic_id: uuid.UUID
) -> list[AppointmentType]:
    statement = (
        select(AppointmentType)
        .where(AppointmentType.clinic_id == clinic_id)
        .order_by(AppointmentType.name)
    )
    return list((await session.scalars(statement)).all())


async def get_availability(
    session: AsyncSession, *, clinic_id: uuid.UUID, doctor_id: uuid.UUID | None = None
) -> tuple[list[AvailabilityRule], list[AvailabilityException]]:
    """The weekly hours and the dated changes of one doctor, or of all of them."""
    rules = (
        select(AvailabilityRule)
        .where(AvailabilityRule.clinic_id == clinic_id)
        .order_by(AvailabilityRule.weekday, AvailabilityRule.start_time)
    )
    exceptions = (
        select(AvailabilityException)
        .where(AvailabilityException.clinic_id == clinic_id)
        .order_by(AvailabilityException.on_date, AvailabilityException.start_time)
    )
    if doctor_id is not None:
        rules = rules.where(AvailabilityRule.doctor_id == doctor_id)
        exceptions = exceptions.where(AvailabilityException.doctor_id == doctor_id)
    return list(await session.scalars(rules)), list(await session.scalars(exceptions))


async def count_upcoming_active(
    session: AsyncSession, *, clinic_id: uuid.UUID, doctor_id: uuid.UUID
) -> int:
    """Active appointments or holds for the doctor that start now or later."""
    count = await session.scalar(
        select(func.count())
        .select_from(Appointment)
        .where(
            Appointment.clinic_id == clinic_id,
            Appointment.doctor_id == doctor_id,
            Appointment.status.in_(ACTIVE_STATUSES),
            func.lower(Appointment.during) >= func.now(),
        )
    )
    return int(count or 0)


async def count_by_status(session: AsyncSession, *, clinic_id: uuid.UUID) -> dict[str, int]:
    rows = await session.execute(
        select(Appointment.status, func.count())
        .where(Appointment.clinic_id == clinic_id)
        .group_by(Appointment.status)
    )
    return {str(status): int(count) for status, count in rows.tuples()}


async def list_appointments(
    session: AsyncSession, *, page: PageRequest, filters: AppointmentFilter
) -> PageResult[AppointmentView]:
    """Appointments ordered by start time, then id."""
    statement = _appointment_view_statement(filters.clinic_id)
    if filters.doctor_id is not None:
        statement = statement.where(Appointment.doctor_id == filters.doctor_id)
    if filters.patient_id is not None:
        statement = statement.where(Appointment.patient_id == filters.patient_id)
    if filters.status is not None:
        statement = statement.where(Appointment.status == filters.status)
    if filters.starts_from is not None:
        statement = statement.where(func.lower(Appointment.during) >= filters.starts_from)
    if filters.starts_before is not None:
        statement = statement.where(func.lower(Appointment.during) < filters.starts_before)

    rows, total = await fetch_page(session, statement, page)
    views = await with_last_change(
        session, clinic_id=filters.clinic_id, views=[_to_view(row) for row in rows]
    )
    await _record_views(session, views)
    return PageResult(items=views, total=total, limit=page.limit, offset=page.offset)


async def agenda_of(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    doctor_id: uuid.UUID,
    starts_from: datetime,
    starts_before: datetime,
    now: datetime,
) -> list[AppointmentView]:
    """What occupied or occupies one doctor's time in a range of dates.

    What was cancelled or moved does not, nor a held time whose hold ran out.
    """
    rows = await session.execute(
        _appointment_view_statement(clinic_id).where(
            Appointment.doctor_id == doctor_id,
            Appointment.status.not_in((AppointmentStatus.CANCELLED, AppointmentStatus.RESCHEDULED)),
            or_(Appointment.expires_at.is_(None), Appointment.expires_at > now),
            func.lower(Appointment.during) >= starts_from,
            func.lower(Appointment.during) < starts_before,
        )
    )
    views = await with_last_change(
        session, clinic_id=clinic_id, views=[_to_view(row) for row in rows]
    )
    await _record_views(session, views)
    return views


async def upcoming(
    session: AsyncSession, *, clinic_id: uuid.UUID, now: datetime
) -> list[tuple[AppointmentView, bool, datetime | None]]:
    """Every appointment still to come, soonest first; whether its doctor still works here;
    and when a member of staff put it on that date against the clinic's hours, if one did.

    For `agenda.conflicts`, which records what it shows. This records nothing: most of these
    never leave the process.
    """
    placed = (
        select(func.max(AppointmentEvent.occurred_at))
        .where(
            AppointmentEvent.clinic_id == clinic_id,
            # Only an override carries a reason on these two kinds (`booking.book`).
            AppointmentEvent.reason.is_not(None),
            or_(
                and_(
                    AppointmentEvent.appointment_id == Appointment.id,
                    AppointmentEvent.kind == AppointmentEventKind.BOOKED,
                ),
                and_(
                    AppointmentEvent.appointment_id == Appointment.rescheduled_from_appointment_id,
                    AppointmentEvent.kind == AppointmentEventKind.RESCHEDULED,
                ),
            ),
        )
        .correlate(Appointment)
        .scalar_subquery()
    )
    rows = await session.execute(
        _appointment_view_statement(clinic_id)
        .add_columns(Doctor.active, placed)
        .where(
            Appointment.status.in_((AppointmentStatus.SCHEDULED, AppointmentStatus.CONFIRMED)),
            func.lower(Appointment.during) > now,
        )
    )
    return [(_to_view(view), active, placed_at) for *view, active, placed_at in rows]


async def show(
    session: AsyncSession, *, clinic_id: uuid.UUID, views: list[AppointmentView]
) -> list[AppointmentView]:
    """These appointments with their last change, recorded as read. For a caller that chose
    them out of `upcoming`."""
    shown = await with_last_change(session, clinic_id=clinic_id, views=views)
    await _record_views(session, shown)
    return shown


async def get_appointment(
    session: AsyncSession, *, clinic_id: uuid.UUID, appointment_id: uuid.UUID
) -> AppointmentView | None:
    row = (
        await session.execute(
            _appointment_view_statement(clinic_id).where(Appointment.id == appointment_id)
        )
    ).first()
    if row is None:
        return None
    [view] = await show(session, clinic_id=clinic_id, views=[_to_view(row)])
    return view


async def has_time_reserved(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> bool:
    """Whether the patient still occupies a doctor's time, now or later.

    Reads no patient data, so it records nothing. A lapsed hold does not count.
    """
    found = await session.scalar(
        select(Appointment.id)
        .where(
            Appointment.clinic_id == clinic_id,
            Appointment.patient_id == patient_id,
            Appointment.status.in_(ACTIVE_STATUSES),
            func.upper(Appointment.during) > func.now(),
            or_(Appointment.expires_at.is_(None), Appointment.expires_at > func.now()),
        )
        .limit(1)
    )
    return found is not None


async def list_patient_appointments(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> list[AppointmentView]:
    rows = await session.execute(
        _appointment_view_statement(clinic_id).where(Appointment.patient_id == patient_id)
    )
    return await show(session, clinic_id=clinic_id, views=[_to_view(row) for row in rows])


async def appointment_history(
    session: AsyncSession, *, clinic_id: uuid.UUID, appointment_id: uuid.UUID
) -> list[HistoryEntry] | None:
    """Everything that happened to one appointment, oldest first. None if there is none.

    Moving an appointment makes another one, so this follows the moves both ways: whoever asks
    about the one on the new date sees that it was moved, and from when.
    """
    if await get_appointment(session, clinic_id=clinic_id, appointment_id=appointment_id) is None:
        return None

    moves = [
        _moves(clinic_id, appointment_id, "earlier", link=Appointment.id, to="replaces"),
        _moves(
            clinic_id,
            appointment_id,
            "later",
            link=Appointment.rescheduled_from_appointment_id,
            to="id",
        ),
    ]
    rows = await session.execute(
        select(AppointmentEvent, User.full_name, func.lower(Appointment.during))
        .join(Appointment, Appointment.id == AppointmentEvent.appointment_id)
        .outerjoin(User, User.id == AppointmentEvent.actor_user_id)
        .where(
            Appointment.clinic_id == clinic_id,
            or_(*(Appointment.id.in_(select(found.c.id)) for found in moves)),
        )
        .order_by(AppointmentEvent.occurred_at, AppointmentEvent.id)
    )
    history = [HistoryEntry(event, name, start) for event, name, start in rows]
    patient_id = await session.scalar(
        select(Appointment.patient_id).where(Appointment.id == appointment_id)
    )
    others = {entry.event.appointment_id for entry in history} - {appointment_id}
    await record_accesses(
        session,
        AccessAction.READ,
        [
            Access(resource="appointments", resource_id=str(other), patient_id=patient_id)
            for other in others
        ],
    )
    return history


def _moves(
    clinic_id: uuid.UUID,
    appointment_id: uuid.UUID,
    name: str,
    *,
    link: InstrumentedAttribute[Any],
    to: str,
) -> Any:
    """This appointment and those its moves lead to, one way: every row whose `link` is the
    `to` of one already found. A date held for the patient to choose points back too, but
    nothing has happened to it, so it adds nothing to a history."""
    columns = (Appointment.id, Appointment.rescheduled_from_appointment_id.label("replaces"))
    found = (
        select(*columns, literal(0).label("step"))
        .where(Appointment.clinic_id == clinic_id, Appointment.id == appointment_id)
        .cte(name, recursive=True)
    )
    return found.union_all(
        select(*columns, found.c.step + 1).where(
            Appointment.clinic_id == clinic_id,
            link == found.c[to],
            found.c.step < MAX_MOVES,
        )
    )


@dataclass(frozen=True, slots=True)
class EscalationView:
    """A case with who and what it is about, and who closed it.

    Joined here for the same reason appointments carry names: the queue is read as a
    list, and a screen that joined per row would issue one query per line.
    """

    escalation: Escalation
    patient: Patient | None
    appointment: Appointment | None
    doctor_name: str | None
    location_name: str | None
    appointment_type_name: str | None
    resolved_by_name: str | None


def _escalation_statement(clinic_id: uuid.UUID) -> Select[Any]:
    """Open escalations first; among them the soonest upcoming appointment first.

    A patient with an appointment tomorrow is more urgent than one next month, so cases
    about upcoming appointments come first, soonest first (the client's adjustment of 9
    December). Cases about no appointment, or one that is past or no longer stands, follow,
    newest first. A receptionist works the open ones; the resolved ones are history. Patients
    are joined outer because an escalation may have none -- an unrecognised
    sender is itself a reason to escalate, and nobody knows who it was.
    The cases of a soft-deleted patient are left out, as their appointments are.
    """
    upcoming = and_(
        Appointment.status.in_(ACTIVE_STATUSES), func.lower(Appointment.during) > func.now()
    )
    return (
        select(
            Escalation,
            Patient,
            Appointment,
            Doctor.full_name,
            Location.name,
            AppointmentType.name,
            User.full_name,
        )
        .outerjoin(Patient, Patient.id == Escalation.patient_id)
        .outerjoin(Appointment, Appointment.id == Escalation.appointment_id)
        .outerjoin(Doctor, Doctor.id == Appointment.doctor_id)
        .outerjoin(Location, Location.id == Appointment.location_id)
        .outerjoin(AppointmentType, AppointmentType.id == Appointment.appointment_type_id)
        .outerjoin(User, User.id == Escalation.resolved_by)
        .where(Escalation.clinic_id == clinic_id, Patient.deleted_at.is_(None))
        .order_by(
            # `open` sorts before `resolved` alphabetically, which is the order
            # wanted, but relying on that would break if a status were renamed.
            (Escalation.status != EscalationStatus.OPEN),
            # Upcoming appointments before everything else, soonest first. The second key is
            # null for the rest, and a null sorts last, so they fall through to newest first.
            case((upcoming, 0), else_=1),
            case((upcoming, func.lower(Appointment.during))),
            Escalation.created_at.desc(),
            Escalation.id,
        )
    )


async def _record_escalation_views(session: AsyncSession, views: list[EscalationView]) -> None:
    """One audit entry per escalation that names a patient.

    An escalation row carries a patient's name and the reason a human is needed,
    so reading the queue is reading patient data. Rows with no patient are not
    patient data and are not recorded as such.
    """
    accesses = [
        Access(
            resource="escalations",
            resource_id=str(view.escalation.id),
            patient_id=view.escalation.patient_id,
        )
        for view in views
        if view.escalation.patient_id is not None
    ]
    if accesses:
        await record_accesses(session, AccessAction.READ, accesses)


async def list_escalations(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    page: PageRequest,
    status: EscalationStatus | None = None,
    patient_id: uuid.UUID | None = None,
) -> PageResult[EscalationView]:
    """The queue staff work from. Open first, newest first."""
    statement = _escalation_statement(clinic_id)
    if status is not None:
        statement = statement.where(Escalation.status == status)
    if patient_id is not None:
        statement = statement.where(Escalation.patient_id == patient_id)

    rows, total = await fetch_page(session, statement, page)
    views = [EscalationView(*row) for row in rows]
    await _record_escalation_views(session, views)
    return PageResult(items=views, total=total, limit=page.limit, offset=page.offset)


async def count_open_escalations(session: AsyncSession, *, clinic_id: uuid.UUID) -> int:
    """How many things are waiting for a person. For a badge, so no names load."""
    return (
        await session.scalar(
            select(func.count())
            .select_from(Escalation)
            .where(
                Escalation.clinic_id == clinic_id,
                Escalation.status == EscalationStatus.OPEN,
                not_deleted(Escalation.patient_id),
            )
        )
    ) or 0


async def is_open_case_of(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    escalation_id: uuid.UUID,
    patient_id: uuid.UUID,
) -> bool:
    """Whether this case is open and about this patient, which is what lets reception see how
    to reach them (ADR-13). Reads no patient data, so it records nothing."""
    found = await session.scalar(
        select(Escalation.id).where(
            Escalation.id == escalation_id,
            Escalation.clinic_id == clinic_id,
            Escalation.patient_id == patient_id,
            Escalation.status == EscalationStatus.OPEN,
        )
    )
    return found is not None


async def resolve_escalation(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    escalation_id: uuid.UUID,
    resolved_by: uuid.UUID,
    note: str,
    now: datetime,
) -> EscalationView | None:
    """Mark one escalation dealt with. Returns None if there is nothing open.

    Resolving is the only change a human can make to the row: it is never
    deleted, so nothing leaves the queue without a record of who closed it, when
    and what they did about it. Re-resolving an already-resolved row returns None
    rather than moving `resolved_at`, because the first person dealt with it and
    that is the time that matters. The row is locked so that this holds for two
    people closing it at the same moment too.
    """
    escalation = await session.scalar(
        select(Escalation)
        .where(
            Escalation.id == escalation_id,
            Escalation.clinic_id == clinic_id,
            Escalation.status == EscalationStatus.OPEN,
        )
        .with_for_update()
    )
    if escalation is None:
        return None

    escalation.status = EscalationStatus.RESOLVED
    escalation.resolved_at = now
    escalation.resolved_by = resolved_by
    escalation.resolution_note = note
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(
            resource="escalations",
            resource_id=str(escalation.id),
            patient_id=escalation.patient_id,
            detail={"changed": "status, resolution_note"},
        ),
    )
    await session.flush()

    row = (
        await session.execute(
            _escalation_statement(clinic_id).where(Escalation.id == escalation_id)
        )
    ).first()
    return None if row is None else EscalationView(*row)
