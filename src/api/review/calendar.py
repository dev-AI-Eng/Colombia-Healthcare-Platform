"""The real agenda of a month, doctor by doctor, and the appointments that no longer fit in it."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel

from src.api.dependencies import ClinicScopeDep, PageDep, SessionDep, require_found
from src.api.review.schemas import AppointmentOut, Page
from src.core.timezones import BOGOTA
from src.scheduling import agenda, repository
from src.scheduling.agenda import Conflict, ConflictKind, Span
from src.scheduling.availability import colombian_holidays

router = APIRouter()


class SpanOut(BaseModel):
    start: dt.datetime
    end: dt.datetime


class HoursOut(SpanOut):
    #: Null for an opening added for that date alone, which names no site.
    location_name: str | None


class TimeOffOut(BaseModel):
    #: Both null when the doctor is away the whole day.
    start: dt.time | None
    end: dt.time | None


class DayOut(BaseModel):
    date: dt.date
    holiday: str | None
    hours: list[HoursOut]
    time_off: list[TimeOffOut]
    appointments: list[AppointmentOut]
    free: list[SpanOut]
    free_minutes: int

    @classmethod
    def build(cls, day: agenda.Day) -> DayOut:
        return cls(
            date=day.date,
            holiday=day.holiday,
            hours=[
                HoursOut(**_local(hours.span), location_name=hours.location_name)
                for hours in day.hours
            ],
            time_off=[TimeOffOut(start=start, end=end) for start, end in day.time_off],
            appointments=[AppointmentOut.build(view) for view in day.appointments],
            free=[SpanOut(**_local(span)) for span in day.free],
            free_minutes=int(sum((end - start).total_seconds() for start, end in day.free) // 60),
        )


def _local(span: Span) -> dict[str, dt.datetime]:
    start, end = span
    return {"start": start.astimezone(BOGOTA), "end": end.astimezone(BOGOTA)}


class CalendarOut(BaseModel):
    doctor_id: uuid.UUID
    doctor_name: str
    specialty: str
    #: False once the doctor has left the clinic: nothing of theirs is free any more.
    active: bool
    month: str
    days: list[DayOut]


@router.get(
    "/doctors/{doctor_id}/calendar",
    response_model=CalendarOut,
    summary="One doctor's month: hours, time off, appointments and what is free",
)
async def doctor_calendar(
    session: SessionDep,
    scope: ClinicScopeDep,
    doctor_id: uuid.UUID,
    month: Annotated[str, Query(pattern=r"^20\d\d-(0[1-9]|1[0-2])$", description="As 2027-01.")],
) -> CalendarOut:
    """Every day of the month. Cancelled and moved appointments are left out; a time held for
    a patient who is choosing is shown."""
    found = require_found(
        await agenda.month(
            session,
            clinic_id=scope.clinic_id,
            doctor_id=doctor_id,
            first=dt.date.fromisoformat(f"{month}-01"),
            now=dt.datetime.now(BOGOTA),
        ),
        "Doctor",
    )
    return CalendarOut(
        doctor_id=found.doctor.id,
        doctor_name=found.doctor.full_name,
        specialty=found.doctor.specialty,
        active=found.doctor.active,
        month=month,
        days=[DayOut.build(day) for day in found.days],
    )


class ConflictOut(BaseModel):
    kind: ConflictKind
    detail_es: str
    appointment: AppointmentOut
    #: The same patient's other appointment, when that is what is wrong.
    other: AppointmentOut | None


def _in_words(conflict: Conflict) -> str:
    view = conflict.appointment
    match conflict.kind:
        case ConflictKind.DOCTOR_INACTIVE:
            return f"{view.doctor_name} ya no atiende en la clínica."
        case ConflictKind.TIME_OFF:
            return f"{view.doctor_name} tiene una ausencia registrada a esa hora."
        case ConflictKind.HOLIDAY:
            day = AppointmentOut.build(view).start.date()
            return f"Ese día es festivo: {colombian_holidays(day.year)[day]}."
        case ConflictKind.OUTSIDE_HOURS:
            return f"{view.doctor_name} no atiende a esa hora en {view.location_name}."
        case ConflictKind.PATIENT_OVERLAP:
            other = f" con {conflict.other.doctor_name}" if conflict.other else ""
            return f"La misma persona tiene otra cita a esa hora{other}."


@router.get(
    "/conflicts",
    response_model=Page[ConflictOut],
    summary="Appointments still to come that no longer fit the agenda",
)
async def list_conflicts(
    session: SessionDep, scope: ClinicScopeDep, page: PageDep
) -> Page[ConflictOut]:
    """Soonest first. What makes one is in `agenda.conflicts`."""
    found = await agenda.conflicts(session, clinic_id=scope.clinic_id, now=dt.datetime.now(BOGOTA))
    shown = found[page.offset : page.offset + page.limit]
    views = {
        view.appointment.id: view
        for conflict in shown
        for view in (conflict.appointment, conflict.other)
        if view is not None
    }
    out = {
        view.appointment.id: AppointmentOut.build(view)
        for view in await repository.show(
            session, clinic_id=scope.clinic_id, views=list(views.values())
        )
    }
    return Page[ConflictOut](
        items=[
            ConflictOut(
                kind=conflict.kind,
                detail_es=_in_words(conflict),
                appointment=out[conflict.appointment.appointment.id],
                other=out[conflict.other.appointment.id] if conflict.other else None,
            )
            for conflict in shown
        ],
        total=len(found),
        limit=page.limit,
        offset=page.offset,
    )
