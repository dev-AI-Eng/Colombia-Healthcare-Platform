"""A doctor's real month, and the appointments that no longer fit in anybody's.

Both are worked out from the same rules, dated changes, holidays and appointments as a search
for a free time (`offers`) and a booking (`booking`), with the same functions, so the calendar
cannot show as free a time that booking would refuse for its hours.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.timezones import BOGOTA
from src.registry import repository as registry
from src.registry.models import Doctor
from src.scheduling import repository
from src.scheduling.availability import (
    Window,
    colombian_holidays,
    fits,
    free_windows,
    open_windows,
)
from src.scheduling.models import AvailabilityException, AvailabilityRule, ExceptionKind
from src.scheduling.offers import load_busy
from src.scheduling.repository import AppointmentView

type Span = tuple[dt.datetime, dt.datetime]


@dataclass(frozen=True, slots=True)
class Hours:
    """A time the doctor sees patients, and where. An opening added for one date names no
    site."""

    span: Span
    location_name: str | None


@dataclass(frozen=True, slots=True)
class Day:
    date: dt.date
    holiday: str | None
    hours: list[Hours]
    #: When the doctor is away. No times means the whole day.
    time_off: list[tuple[dt.time | None, dt.time | None]]
    appointments: list[AppointmentView]
    #: What is left to offer, from now on.
    free: list[Span]


@dataclass(frozen=True, slots=True)
class Month:
    doctor: Doctor
    days: list[Day]


async def month(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    doctor_id: uuid.UUID,
    first: dt.date,
    now: dt.datetime,
) -> Month | None:
    """Every day of the month that starts on `first`. None if the clinic has no such doctor."""
    doctor = await registry.get_doctor(session, clinic_id=clinic_id, doctor_id=doctor_id)
    if doctor is None:
        return None
    following = (first + dt.timedelta(days=31)).replace(day=1)
    dates = [first + dt.timedelta(days=offset) for offset in range((following - first).days)]

    rules, exceptions = await repository.get_availability(
        session, clinic_id=clinic_id, doctor_id=doctor_id
    )
    sites = {
        place.id: place.name
        for place in await registry.list_locations(session, clinic_id=clinic_id)
    }
    busy = await load_busy(
        session, clinic_id=clinic_id, doctor_id=doctor_id, start_date=first, end_date=dates[-1]
    )
    by_day: dict[dt.date, list[AppointmentView]] = defaultdict(list)
    for view in await repository.agenda_of(
        session,
        clinic_id=clinic_id,
        doctor_id=doctor_id,
        starts_from=_midnight(first),
        starts_before=_midnight(following),
        now=now,
    ):
        by_day[_start(view).astimezone(BOGOTA).date()].append(view)

    changes = [row.exception() for row in exceptions]
    away = [change for change in changes if change.kind == ExceptionKind.UNAVAILABLE]

    def day(date: dt.date) -> Day:
        hours = [
            Hours(window.as_instants(), sites.get(site))
            for site in sorted({rule.location_id for rule in rules}, key=str)
            for window in open_windows(
                date, [rule.rule() for rule in rules if rule.location_id == site], away
            )
        ]
        hours += [Hours(window.as_instants(), None) for window in open_windows(date, [], changes)]
        windows = open_windows(date, [rule.rule() for rule in rules], changes)
        free = free_windows(windows, busy, now=now) if doctor.active else []
        return Day(
            date=date,
            holiday=colombian_holidays(date.year).get(date),
            hours=sorted(hours, key=lambda found: found.span),
            time_off=[(change.start, change.end) for change in away if change.on_date == date],
            appointments=by_day[date],
            free=[(max(start, now), end) for start, end in free if end > now],
        )

    return Month(doctor=doctor, days=[day(date) for date in dates])


def _midnight(date: dt.date) -> dt.datetime:
    return dt.datetime.combine(date, dt.time.min, tzinfo=BOGOTA)


def _start(view: AppointmentView) -> dt.datetime:
    return _span(view)[0]


def _span(view: AppointmentView) -> Span:
    start, end = view.appointment.during.lower, view.appointment.during.upper
    if start is None or end is None:
        # Unreachable for stored rows: a CHECK constraint requires both bounds.
        raise ValueError(f"Appointment {view.appointment.id} has an unbounded time range")
    return start, end


class ConflictKind(StrEnum):
    DOCTOR_INACTIVE = "doctor_inactive"
    TIME_OFF = "time_off"
    HOLIDAY = "holiday"
    OUTSIDE_HOURS = "outside_hours"
    PATIENT_OVERLAP = "patient_overlap"


@dataclass(frozen=True, slots=True)
class Conflict:
    kind: ConflictKind
    appointment: AppointmentView
    #: The other appointment, when what is wrong is that there are two.
    other: AppointmentView | None = None


async def conflicts(
    session: AsyncSession, *, clinic_id: uuid.UUID, now: dt.datetime
) -> list[Conflict]:
    """Appointments still to come that somebody has to look at, soonest first.

    The clinic changed after they were made: the doctor left, or took that day off, or the
    hours moved. Or the same patient has two at the same time with two doctors, which no
    constraint forbids because each doctor is free.

    An appointment a member of staff put outside the hours on purpose is where they want it,
    so its hours are not a conflict. Time off entered after that decision is.

    Records nothing: the caller records those it shows (`repository.show`).
    """
    coming = await repository.upcoming(session, clinic_id=clinic_id, now=now)
    rules, exceptions = await repository.get_availability(session, clinic_id=clinic_id)
    hours: dict[uuid.UUID, list[AvailabilityRule]] = defaultdict(list)
    for rule in rules:
        hours[rule.doctor_id].append(rule)
    changes: dict[uuid.UUID, list[AvailabilityException]] = defaultdict(list)
    for change in exceptions:
        changes[change.doctor_id].append(change)

    found: list[Conflict] = []
    earlier: dict[uuid.UUID, list[AppointmentView]] = defaultdict(list)
    for view, active, placed_at in coming:
        appointment = view.appointment
        kind = (
            _misfit(
                _span(view),
                appointment.location_id,
                hours[appointment.doctor_id],
                changes[appointment.doctor_id],
                placed_at,
            )
            if active
            else ConflictKind.DOCTOR_INACTIVE
        )
        if kind is not None:
            found.append(Conflict(kind, view))
        start = _start(view)
        # Only those still going on when this one starts can overlap it, or a later one.
        still = [other for other in earlier[appointment.patient_id] if _span(other)[1] > start]
        found += [Conflict(ConflictKind.PATIENT_OVERLAP, other, view) for other in still]
        earlier[appointment.patient_id] = [*still, view]
    return sorted(found, key=lambda conflict: _start(conflict.appointment))


def _misfit(
    span: Span,
    location_id: uuid.UUID,
    rules: Sequence[AvailabilityRule],
    exceptions: Sequence[AvailabilityException],
    placed_at: dt.datetime | None,
) -> ConflictKind | None:
    """Why the doctor does not see patients then, or None if they do."""
    start, end = span
    day = start.astimezone(BOGOTA).date()
    there = [rule.rule() for rule in rules if rule.location_id == location_id]
    if fits(open_windows(day, there, [row.exception() for row in exceptions]), start, end):
        return None

    away = [row for row in exceptions if _closes(row, day, span)]
    if away and (placed_at is None or any(row.created_at > placed_at for row in away)):
        return ConflictKind.TIME_OFF
    if placed_at is not None:
        return None
    if day in colombian_holidays(day.year):
        return ConflictKind.HOLIDAY
    # A doctor with no hours at all is a schedule nobody has loaded yet. The clinic's setup
    # page says so once; here it would be every appointment they have.
    return ConflictKind.OUTSIDE_HOURS if rules else None


def _closes(row: AvailabilityException, day: dt.date, span: Span) -> bool:
    if row.kind is not ExceptionKind.UNAVAILABLE or row.on_date != day:
        return False
    if row.start_time is None or row.end_time is None:
        return True
    start, end = span
    away_from, away_until = Window(day, row.start_time, row.end_time).as_instants()
    return away_from < end and away_until > start
