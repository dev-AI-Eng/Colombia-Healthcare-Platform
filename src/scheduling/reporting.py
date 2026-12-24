"""Management reports, computed from events rather than from current status.

ADR-14. An appointment rescheduled twice and then attended reads as
`completed` today, so a funnel built on status cannot say it was ever moved —
which is the number a manager is looking for. Every figure here comes from
`app.appointment_events`, which is append-only.

Four decisions that shape the output more than the SQL does:

**Every percentage carries its formula.** Rev3 requires it printed on the
report, and the reason is that "no-show %" has at least three defensible
denominators. A manager comparing this month to last needs to know the number
means the same thing both times, and the only way to guarantee that is to
state it rather than document it elsewhere.

**Small groups are suppressed, not rounded.** A no-show rate computed from
three patients in one neighbourhood is unreliable *and* re-identifying: in a
small barrio, "2 of 3 missed" names people. Rev3 asks for suppression and this
is `MIN_GROUP_SIZE`, applied before any rate is computed rather than after.

**Punctuality reports its own coverage.** Rev3: "computed only where both times
were recorded, with recording coverage shown". A mean delay over a tenth of the
rows is a mean over the appointments somebody happened to log, not over the
clinic, and presenting it without the coverage invites a decision it cannot
support.

**Nothing here masks anything.** The repository returns numbers and ids; the
API layer decides what a role may see (ADR-13). A reporting module that also
masked would be two places deciding one thing.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import Final

from sqlalchemy import Select, and_, func, not_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_accesses
from src.core.pagination import PageRequest, PageResult, fetch_page
from src.core.timezones import BOGOTA
from src.registry.models import Doctor, Patient
from src.scheduling.events import (
    ACTOR_PATIENT,
    CHANNEL_EMAIL,
    CHANNEL_SIMULATOR,
    CHANNEL_SMS,
    CHANNEL_WHATSAPP,
)
from src.scheduling.models import (
    Appointment,
    AppointmentEvent,
    AppointmentEventKind,
    AppointmentStatus,
    CancelledBy,
)

#: Below this, a geographic group is suppressed rather than published. Five is
#: the smallest number that is defensible for both reasons at once: a rate from
#: four rows is noise, and in a small neighbourhood it also identifies people.
MIN_GROUP_SIZE: Final = 5

#: The formula printed beside each percentage. Stated rather than documented,
#: because a rate whose denominator is implicit is a rate that gets compared
#: against a different one next month.
# Each line below suppresses RUF001: the multiplication sign is deliberate.
# These strings
# are printed on a report a clinic manager reads, where "x" reads as an unknown
# rather than as "times" -- and §10 makes patient- and staff-facing copy Spanish
# with the typography a Spanish reader expects.
FORMULAS: Final[dict[str, str]] = {
    "confirmation_pct": "confirmados ÷ (confirmados + no confirmados agendados) × 100",  # noqa: RUF001
    "cancellation_pct": "cancelados ÷ total agendado × 100",  # noqa: RUF001
    "no_show_pct": "no asistió ÷ (completados + no asistió) × 100",  # noqa: RUF001
    "compliance_pct": "completados ÷ total agendado × 100",  # noqa: RUF001
}


@dataclass(frozen=True, slots=True)
class ReportFilter:
    """What the manager asked for. Every field narrows the query."""

    clinic_id: uuid.UUID
    start_date: dt.date
    end_date: dt.date
    doctor_id: uuid.UUID | None = None
    location_id: uuid.UUID | None = None
    specialty: str | None = None


@dataclass(frozen=True, slots=True)
class Funnel:
    """Counts per event kind, over the filtered range."""

    offered: int = 0
    confirmed: int = 0
    rescheduled: int = 0
    cancelled: int = 0
    no_show: int = 0
    completed: int = 0
    #: Appointments whose `during` starts in the range, whatever happened to
    #: them. The denominator of cancellation and compliance, because an
    #: appointment nobody touched still counts as scheduled.
    scheduled: int = 0

    def percentages(self) -> dict[str, float | None]:
        """The four rates, or None where the denominator is zero.

        None rather than 0.0: a clinic with no appointments has no no-show
        rate, and printing 0% would read as perfect attendance.
        """
        return {
            "confirmation_pct": _rate(self.confirmed, self.scheduled),
            "cancellation_pct": _rate(self.cancelled, self.scheduled),
            "no_show_pct": _rate(self.no_show, self.completed + self.no_show),
            "compliance_pct": _rate(self.completed, self.scheduled),
        }


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator * 100 / denominator, 1)


@dataclass(frozen=True, slots=True)
class CancellationReason:
    reason: str
    count: int
    #: Who cancelled. A patient cancelling and the clinic cancelling are
    #: different facts, and a breakdown that merges them hides which.
    actor: str


@dataclass(frozen=True, slots=True)
class ZoneRow:
    """No-show rate for one municipality and neighbourhood.

    `suppressed` is True when the group is below `MIN_GROUP_SIZE`, and then
    `no_show_pct` is None. The row is still returned so the report can say
    "three groups suppressed" rather than silently omitting them -- a reader
    who cannot see that data was withheld will read the rest as complete.
    """

    municipality_divipola: str | None
    neighborhood: str | None
    appointments: int
    no_shows: int
    no_show_pct: float | None
    suppressed: bool


@dataclass(frozen=True, slots=True)
class PunctualityRow:
    """Start delay and overrun for one doctor, with the coverage behind them.

    Both figures are in minutes and both may be None. `recorded` against
    `total` is what tells a manager whether to trust them: 4 of 90 is not a
    measurement of the doctor, it is a measurement of who remembers to press
    buttons.
    """

    doctor_id: uuid.UUID
    doctor_name: str
    total: int
    recorded_start: int
    recorded_end: int
    mean_start_delay_minutes: float | None
    mean_overrun_minutes: float | None

    @property
    def start_coverage_pct(self) -> float | None:
        return _rate(self.recorded_start, self.total)

    @property
    def end_coverage_pct(self) -> float | None:
        return _rate(self.recorded_end, self.total)


@dataclass(frozen=True, slots=True)
class Summary:
    """Everything the summary panel shows, with its formulas."""

    funnel: Funnel
    percentages: dict[str, float | None]
    formulas: dict[str, str] = field(default_factory=lambda: dict(FORMULAS))
    cancellations: tuple[CancellationReason, ...] = ()


def _doctors_in(filters: ReportFilter, specialty: str) -> Select[tuple[uuid.UUID]]:
    """The clinic's doctors of one specialty, as the clinic writes it."""
    return select(Doctor.id).where(
        Doctor.clinic_id == filters.clinic_id, Doctor.specialty == specialty
    )


def _in_range[R: tuple[object, ...]](statement: Select[R], filters: ReportFilter) -> Select[R]:
    """Apply the date range and the optional narrowing to an events query.

    The range selects appointments by their date, exactly as `_scheduled_in_range` does, and
    an event counts when its appointment is one of them, whenever it was recorded. Counting
    events by when they happened over appointments by their date mixed two populations: a
    cancellation made today for last month's appointment entered this month's rate, and the
    rates passed 100%. An appointment has at most one of each event that ends it, so on the
    same appointments no rate can.

    Generic in the row type: `Select` is invariant, so a non-generic signature
    rejects every concrete query that calls it.
    """
    in_range = _scheduled_in_range(select(Appointment.id), filters)
    statement = statement.where(
        AppointmentEvent.clinic_id == filters.clinic_id,
        AppointmentEvent.appointment_id.in_(in_range),
    )
    if filters.doctor_id is not None:
        statement = statement.where(AppointmentEvent.doctor_id == filters.doctor_id)
    if filters.location_id is not None:
        statement = statement.where(AppointmentEvent.location_id == filters.location_id)
    if filters.specialty is not None:
        statement = statement.where(
            AppointmentEvent.doctor_id.in_(_doctors_in(filters, filters.specialty))
        )
    return statement


def _scheduled_in_range[R: tuple[object, ...]](
    statement: Select[R], filters: ReportFilter
) -> Select[R]:
    """The same narrowing for a query over appointments by their planned start.

    One function for every appointment-based figure, so the denominator of the
    summary, the punctuality table, the doctor report and the drill-down list
    cannot disagree about which appointments are "in the range".
    """
    planned_start = func.lower(Appointment.during)
    statement = statement.where(
        Appointment.clinic_id == filters.clinic_id,
        func.date(planned_start) >= filters.start_date,
        func.date(planned_start) <= filters.end_date,
    )
    if filters.doctor_id is not None:
        statement = statement.where(Appointment.doctor_id == filters.doctor_id)
    if filters.location_id is not None:
        statement = statement.where(Appointment.location_id == filters.location_id)
    if filters.specialty is not None:
        statement = statement.where(
            Appointment.doctor_id.in_(_doctors_in(filters, filters.specialty))
        )
    return statement


async def funnel(session: AsyncSession, filters: ReportFilter) -> Funnel:
    """Counts per event kind, plus the scheduled denominator.

    One query for the events and one for the denominator, rather than a join:
    the denominator counts *appointments in the range*, and an appointment with
    no events at all still belongs in it. A join would drop exactly the rows
    that make the compliance figure meaningful.
    """
    rows = (
        await session.execute(
            _in_range(
                select(AppointmentEvent.kind, func.count()).group_by(AppointmentEvent.kind),
                filters,
            )
        )
    ).all()
    counts = {str(kind): int(count) for kind, count in rows}

    appointments = _scheduled_in_range(select(func.count()).select_from(Appointment), filters)
    scheduled = (await session.execute(appointments)).scalar_one()

    return Funnel(
        offered=counts.get(AppointmentEventKind.OFFERED.value, 0),
        confirmed=counts.get(AppointmentEventKind.CONFIRMED.value, 0),
        rescheduled=counts.get(AppointmentEventKind.RESCHEDULED.value, 0),
        cancelled=counts.get(AppointmentEventKind.CANCELLED.value, 0),
        no_show=counts.get(AppointmentEventKind.NO_SHOW.value, 0),
        completed=counts.get(AppointmentEventKind.COMPLETED.value, 0),
        scheduled=int(scheduled),
    )


async def cancellation_reasons(
    session: AsyncSession, filters: ReportFilter
) -> tuple[CancellationReason, ...]:
    """Cancellations grouped by reason and by who cancelled."""
    rows = (
        await session.execute(
            _in_range(
                select(AppointmentEvent.reason, AppointmentEvent.actor, func.count())
                .where(AppointmentEvent.kind == AppointmentEventKind.CANCELLED)
                .group_by(AppointmentEvent.reason, AppointmentEvent.actor)
                .order_by(func.count().desc()),
                filters,
            )
        )
    ).all()
    return tuple(
        CancellationReason(reason=reason or "sin_motivo", actor=str(actor), count=int(count))
        for reason, actor, count in rows
    )


async def summary(session: AsyncSession, filters: ReportFilter) -> Summary:
    """The summary panel, formulas included."""
    counts = await funnel(session, filters)
    return Summary(
        funnel=counts,
        percentages=counts.percentages(),
        cancellations=await cancellation_reasons(session, filters),
    )


async def zones(session: AsyncSession, filters: ReportFilter) -> tuple[ZoneRow, ...]:
    """No-show rate by municipality and neighbourhood, small groups suppressed.

    Suppression happens before the rate is computed, not after: computing
    "2 of 3 missed" and then hiding it still means the number existed in a
    response somebody could inspect. A group below `MIN_GROUP_SIZE` gets None.

    The null-zone group is returned rather than dropped. Most patients have no
    recorded zone until a clinic's import carries one, and a clinic with no
    zone data should see "we have no zone data" instead of an empty table that
    reads as no no-shows.
    """
    statement = (
        select(
            Patient.municipality_divipola,
            Patient.neighborhood,
            func.count().label("appointments"),
            func.count()
            .filter(AppointmentEvent.kind == AppointmentEventKind.NO_SHOW)
            .label("no_shows"),
        )
        .select_from(AppointmentEvent)
        .join(Appointment, Appointment.id == AppointmentEvent.appointment_id)
        .join(Patient, Patient.id == Appointment.patient_id)
        .where(
            AppointmentEvent.kind.in_(
                (AppointmentEventKind.COMPLETED, AppointmentEventKind.NO_SHOW)
            )
        )
        .group_by(Patient.municipality_divipola, Patient.neighborhood)
        .order_by(func.count().desc())
    )
    rows = (await session.execute(_in_range(statement, filters))).all()

    out: list[ZoneRow] = []
    for municipality, neighborhood, appointments, no_shows in rows:
        total = int(appointments)
        suppressed = total < MIN_GROUP_SIZE
        out.append(
            ZoneRow(
                municipality_divipola=municipality,
                neighborhood=neighborhood,
                appointments=total,
                no_shows=int(no_shows),
                no_show_pct=None if suppressed else _rate(int(no_shows), total),
                suppressed=suppressed,
            )
        )
    return tuple(out)


async def punctuality(session: AsyncSession, filters: ReportFilter) -> tuple[PunctualityRow, ...]:
    """Start delay and overrun per doctor, computed only where recorded.

    Rev3: "computed only where both times were recorded, with recording
    coverage shown". The averages use the rows that have the times; the
    coverage counts all of them. Reporting one without the other is how a mean
    over four appointments gets read as a fact about a doctor.

    Delay is `started_at` minus the planned start, so a doctor who starts early
    shows a negative delay rather than zero -- running ahead is information.
    """
    planned_start = func.lower(Appointment.during)
    planned_end = func.upper(Appointment.during)
    delay_minutes = func.extract("epoch", Appointment.started_at - planned_start) / 60.0
    overrun_minutes = func.extract("epoch", Appointment.ended_at - planned_end) / 60.0

    statement = (
        select(
            Doctor.id,
            Doctor.full_name,
            func.count().label("total"),
            func.count().filter(Appointment.started_at.is_not(None)).label("recorded_start"),
            func.count().filter(Appointment.ended_at.is_not(None)).label("recorded_end"),
            func.avg(delay_minutes).label("mean_delay"),
            func.avg(overrun_minutes).label("mean_overrun"),
        )
        .select_from(Appointment)
        .join(Doctor, Doctor.id == Appointment.doctor_id)
        .group_by(Doctor.id, Doctor.full_name)
        .order_by(Doctor.full_name)
    )
    rows = (await session.execute(_scheduled_in_range(statement, filters))).all()
    return tuple(
        PunctualityRow(
            doctor_id=doctor_id,
            doctor_name=name,
            total=int(total),
            recorded_start=int(recorded_start),
            recorded_end=int(recorded_end),
            mean_start_delay_minutes=None if mean_delay is None else round(float(mean_delay), 1),
            mean_overrun_minutes=None if mean_overrun is None else round(float(mean_overrun), 1),
        )
        for (
            doctor_id,
            name,
            total,
            recorded_start,
            recorded_end,
            mean_delay,
            mean_overrun,
        ) in rows
    )


#: What a patient has said about an upcoming appointment. `NO_RESPONSE` is the
#: follow-up list: reminded, and still silent.
RESPONSE_CONFIRMED: Final = "confirmed"
RESPONSE_CANCELLED: Final = "cancelled"
RESPONSE_NO_RESPONSE: Final = "no_response"
RESPONSE_NOT_YET_REMINDED: Final = "not_yet_reminded"

RESPONSES: Final[frozenset[str]] = frozenset(
    {
        RESPONSE_CONFIRMED,
        RESPONSE_CANCELLED,
        RESPONSE_NO_RESPONSE,
        RESPONSE_NOT_YET_REMINDED,
    }
)


@dataclass(frozen=True, slots=True)
class FollowUpRow:
    appointment_id: uuid.UUID
    patient_id: uuid.UUID
    patient_name: str
    starts_at: dt.datetime
    doctor_name: str
    response: str
    reminded: bool


#: The four answers as conditions, so the limit counts rows of the answer asked for.
#: Only appointments an answer is still about are listed: one that was moved is there as
#: the appointment that replaced it, and one already attended or missed is past calling.
_REMINDED = or_(Appointment.reminder_48h_sent, Appointment.reminder_24h_sent)
_RESPONSE_IS: Final = {
    RESPONSE_CONFIRMED: Appointment.status == AppointmentStatus.CONFIRMED,
    RESPONSE_CANCELLED: Appointment.status == AppointmentStatus.CANCELLED,
    RESPONSE_NO_RESPONSE: and_(Appointment.status == AppointmentStatus.SCHEDULED, _REMINDED),
    RESPONSE_NOT_YET_REMINDED: and_(
        Appointment.status == AppointmentStatus.SCHEDULED, not_(_REMINDED)
    ),
}


def _response_of(appointment: Appointment, *, reminded: bool) -> str:
    """A status plus the reminder flags, as one of four answers."""
    if appointment.status is AppointmentStatus.CONFIRMED:
        return RESPONSE_CONFIRMED
    if appointment.status is AppointmentStatus.CANCELLED:
        return RESPONSE_CANCELLED
    return RESPONSE_NO_RESPONSE if reminded else RESPONSE_NOT_YET_REMINDED


async def follow_up(
    session: AsyncSession,
    filters: ReportFilter,
    *,
    response: str | None = None,
    patient_id: uuid.UUID | None = None,
    limit: int = 200,
    offset: int = 0,
) -> PageResult[FollowUpRow]:
    """Who confirmed, cancelled, or has not answered, soonest first.

    The third category is the point. A `scheduled` appointment means one of
    two different things -- "we reminded them and they went quiet" or "we have
    not reminded them yet" -- and only the first is a phone call. The reminder
    flags separate them, which is why this report works before M4's channels
    exist at all.
    """
    statement = _scheduled_in_range(
        select(Appointment, Doctor.full_name, Patient)
        .join(Doctor, Doctor.id == Appointment.doctor_id)
        .join(Patient, Patient.id == Appointment.patient_id)
        .where(
            Patient.deleted_at.is_(None),
            or_(*_RESPONSE_IS.values()) if response is None else _RESPONSE_IS[response],
        )
        .order_by(func.lower(Appointment.during), Appointment.id),
        filters,
    )
    if patient_id is not None:
        statement = statement.where(Appointment.patient_id == patient_id)
    rows, total = await fetch_page(session, statement, PageRequest(limit=limit, offset=offset))

    out: list[FollowUpRow] = []
    for appointment, doctor_name, patient in rows:
        reminded = bool(appointment.reminder_48h_sent or appointment.reminder_24h_sent)
        out.append(
            FollowUpRow(
                appointment_id=appointment.id,
                patient_id=patient.id,
                patient_name=f"{patient.given_names} {patient.family_names}".strip(),
                starts_at=appointment.during.lower,
                doctor_name=doctor_name,
                response=_response_of(appointment, reminded=reminded),
                reminded=reminded,
            )
        )

    # One audit entry per patient named (rule 8). This report returns patient
    # names, so it is a disclosure however aggregated the screen looks.
    if out:
        await record_accesses(
            session,
            AccessAction.READ,
            [
                Access(
                    resource="appointments",
                    resource_id=str(row.appointment_id),
                    patient_id=row.patient_id,
                )
                for row in out
            ],
        )
    return PageResult(items=out, total=total, limit=limit, offset=offset)


# ------------------------------------------------------------ drill-down list

#: The summary figures a manager can open as a list. `scheduled` is the
#: denominator (appointments by planned start); every other one is an event kind,
#: counted exactly as the funnel counts it.
FIGURE_SCHEDULED: Final = "scheduled"
FIGURES: Final[tuple[str, ...]] = (
    FIGURE_SCHEDULED,
    AppointmentEventKind.OFFERED.value,
    AppointmentEventKind.CONFIRMED.value,
    AppointmentEventKind.RESCHEDULED.value,
    AppointmentEventKind.CANCELLED.value,
    AppointmentEventKind.NO_SHOW.value,
    AppointmentEventKind.COMPLETED.value,
)


@dataclass(frozen=True, slots=True)
class DetailRow:
    """One line behind a summary figure: an event, or an appointment for `scheduled`.

    `patient` is None for a patient deleted since. The row stays, so the list has
    exactly as many lines as the figure it was opened from; the person does not.
    """

    appointment_id: uuid.UUID
    starts_at: dt.datetime
    status: str
    doctor_name: str
    patient: Patient | None
    event: str | None = None
    occurred_at: dt.datetime | None = None
    actor: str | None = None
    channel: str | None = None
    reason: str | None = None
    cancelled_by: str | None = None


async def detail(
    session: AsyncSession,
    filters: ReportFilter,
    *,
    figure: str,
    limit: int | None = 200,
    offset: int = 0,
) -> tuple[tuple[DetailRow, ...], int]:
    """The rows behind one summary figure, and how many there are in all.

    The count is computed with the same narrowing as the funnel, so opening
    "cancelled: 12" lists 12 rows: one per event, which is what the funnel
    counts, not one per appointment. An appointment cancelled, rebooked and
    cancelled again is two lines, as it was two cancellations.

    Patient details are returned unmasked to the caller in this process; the
    API decides what leaves it (ADR-13). One audit entry per patient named.
    """
    if figure not in FIGURES:
        raise ValueError(f"figure must be one of {FIGURES}, got {figure!r}")
    visible = (Patient.id == Appointment.patient_id) & Patient.deleted_at.is_(None)

    rows: list[DetailRow] = []
    if figure == FIGURE_SCHEDULED:
        base = _scheduled_in_range(
            select(Appointment, Doctor.full_name, Patient)
            .join(Doctor, Doctor.id == Appointment.doctor_id)
            .outerjoin(Patient, visible),
            filters,
        )
        total = await session.scalar(
            _scheduled_in_range(select(func.count()).select_from(Appointment), filters)
        )
        page = base.order_by(func.lower(Appointment.during), Appointment.id).offset(offset)
        for appointment, doctor_name, patient in (
            await session.execute(page if limit is None else page.limit(limit))
        ).all():
            rows.append(
                DetailRow(
                    appointment_id=appointment.id,
                    starts_at=appointment.during.lower,
                    status=appointment.status.value,
                    doctor_name=doctor_name,
                    patient=patient,
                )
            )
    else:
        kind = AppointmentEventKind(figure)
        events = _in_range(
            select(AppointmentEvent, Appointment, Doctor.full_name, Patient)
            .join(Appointment, Appointment.id == AppointmentEvent.appointment_id)
            .join(Doctor, Doctor.id == AppointmentEvent.doctor_id)
            .outerjoin(Patient, visible)
            .where(AppointmentEvent.kind == kind),
            filters,
        )
        total = await session.scalar(
            _in_range(
                select(func.count())
                .select_from(AppointmentEvent)
                .where(AppointmentEvent.kind == kind),
                filters,
            )
        )
        by_event = events.order_by(AppointmentEvent.occurred_at, AppointmentEvent.id).offset(offset)
        for event, appointment, doctor_name, patient in (
            await session.execute(by_event if limit is None else by_event.limit(limit))
        ).all():
            rows.append(
                DetailRow(
                    appointment_id=appointment.id,
                    starts_at=appointment.during.lower,
                    status=appointment.status.value,
                    doctor_name=doctor_name,
                    patient=patient,
                    event=event.kind.value,
                    occurred_at=event.occurred_at,
                    actor=event.actor,
                    channel=event.channel,
                    reason=event.reason,
                    cancelled_by=None if event.cancelled_by is None else event.cancelled_by.value,
                )
            )

    named = [row for row in rows if row.patient is not None]
    if named:
        await record_accesses(
            session,
            AccessAction.READ,
            [
                Access(
                    resource="appointments",
                    resource_id=str(row.appointment_id),
                    patient_id=row.patient.id if row.patient else None,
                )
                for row in named
            ],
        )
    return tuple(rows), int(total or 0)


# ------------------------------------------------------------ doctor report

#: How each figure of the doctor report is computed, printed beside it as the
#: summary's formulas are.
DOCTOR_FORMULAS: Final[dict[str, str]] = {
    "days_scheduled": "días distintos con al menos una cita no cancelada",
    "days_worked": (
        "días distintos con al menos una cita completada o con llegada registrada "
        "(Check-in); un día sin registro no cuenta como trabajado"
    ),
    "cancelled_by": (
        "cancelaciones según de quién vino: paciente, médico o clínica; "
        "'sin indicar' cuando el personal no lo registró"
    ),
}

#: Who cancelled, with the column a cancellation nobody attributed falls into.
UNSTATED: Final = "unstated"


@dataclass(frozen=True, slots=True)
class DoctorRow:
    """The basic doctor report: what was scheduled, what happened, and who cancelled."""

    doctor_id: uuid.UUID
    doctor_name: str
    specialty: str
    scheduled: int
    completed: int
    no_show: int
    #: Cancellations by side: patient, doctor, clinic and `unstated`.
    cancelled_by: dict[str, int]
    days_scheduled: int
    days_worked: int

    @property
    def cancelled(self) -> int:
        return sum(self.cancelled_by.values())


async def doctors(session: AsyncSession, filters: ReportFilter) -> tuple[DoctorRow, ...]:
    """One row per doctor with appointments or events in the range.

    Days are Colombian calendar days (`BOGOTA`): an appointment at 7 p.m. is that
    day's work, not the next day's, which it would be in UTC. A day counts as
    worked only on recorded attendance -- completed, or checked in -- so a clinic
    that does not press the buttons sees fewer days worked, never invented ones.
    """
    local_day = func.date(func.timezone(BOGOTA.tzname(None), func.lower(Appointment.during)))
    attended = (
        Appointment.status == AppointmentStatus.COMPLETED
    ) | Appointment.checked_in_at.is_not(None)
    appointment_rows = (
        await session.execute(
            _scheduled_in_range(
                select(
                    Appointment.doctor_id,
                    func.count(),
                    func.count(func.distinct(local_day)).filter(
                        Appointment.status != AppointmentStatus.CANCELLED
                    ),
                    func.count(func.distinct(local_day)).filter(attended),
                ).group_by(Appointment.doctor_id),
                filters,
            )
        )
    ).all()
    event_rows = (
        await session.execute(
            _in_range(
                select(
                    AppointmentEvent.doctor_id,
                    AppointmentEvent.kind,
                    AppointmentEvent.cancelled_by,
                    func.count(),
                )
                .where(
                    AppointmentEvent.kind.in_(
                        (
                            AppointmentEventKind.COMPLETED,
                            AppointmentEventKind.NO_SHOW,
                            AppointmentEventKind.CANCELLED,
                        )
                    )
                )
                .group_by(
                    AppointmentEvent.doctor_id, AppointmentEvent.kind, AppointmentEvent.cancelled_by
                ),
                filters,
            )
        )
    ).all()

    scheduled: dict[uuid.UUID, tuple[int, int, int]] = {
        doctor_id: (int(count), int(days), int(worked))
        for doctor_id, count, days, worked in appointment_rows
    }
    counts: dict[uuid.UUID, dict[str, int]] = {}
    for doctor_id, kind, side, count in event_rows:
        bucket = counts.setdefault(doctor_id, {})
        key = (
            kind.value
            if kind is not AppointmentEventKind.CANCELLED
            else (f"cancelled:{side.value if side is not None else UNSTATED}")
        )
        bucket[key] = bucket.get(key, 0) + int(count)

    ids = set(scheduled) | set(counts)
    if not ids:
        return ()
    names = (
        await session.execute(
            select(Doctor.id, Doctor.full_name, Doctor.specialty).where(Doctor.id.in_(ids))
        )
    ).all()

    out: list[DoctorRow] = []
    for doctor_id, name, specialty in sorted(names, key=lambda row: row[1]):
        bucket = counts.get(doctor_id, {})
        total, days, worked = scheduled.get(doctor_id, (0, 0, 0))
        out.append(
            DoctorRow(
                doctor_id=doctor_id,
                doctor_name=name,
                specialty=specialty,
                scheduled=total,
                completed=bucket.get(AppointmentEventKind.COMPLETED.value, 0),
                no_show=bucket.get(AppointmentEventKind.NO_SHOW.value, 0),
                cancelled_by={
                    side: bucket.get(f"cancelled:{side}", 0)
                    for side in (*(member.value for member in CancelledBy), UNSTATED)
                },
                days_scheduled=days,
                days_worked=worked,
            )
        )
    return tuple(out)


# ------------------------------------------------------------ ROI calculator

#: The conversation's own doors. A reschedule through one of these was done by the
#: patient with the agent; one at the front desk was not. The simulator is the
#: prototype's door to the same graph, so it counts while it is the only one.
AGENT_CHANNELS: Final[tuple[str, ...]] = (
    CHANNEL_WHATSAPP,
    CHANNEL_SMS,
    CHANNEL_EMAIL,
    CHANNEL_SIMULATOR,
)

ROI_FORMULAS: Final[dict[str, str]] = {
    "rescheduled_by_agent": "reprogramaciones hechas por el paciente con el agente, no en recepción",
    "no_shows_avoided": "máx(0, referencia % × (completados + no asistió) ÷ 100 - no asistió)",  # noqa: RUF001
    "value": "(reprogramadas con el agente + inasistencias evitadas) × precio de la consulta",  # noqa: RUF001
    "cost": "costo mensual de la plataforma × días del rango ÷ 30",  # noqa: RUF001
    "roi_pct": "(valor - costo) ÷ costo × 100",  # noqa: RUF001
}


@dataclass(frozen=True, slots=True)
class Roi:
    """The ROI calculator's answer, every component shown.

    The clinic supplies the two prices, and optionally its no-show rate before
    the platform; nothing here assumes one. Without a reference rate no
    inasistencia is counted as avoided, and the figure says so by being zero.
    """

    days: int
    consultation_price: float
    monthly_cost: float
    baseline_no_show_pct: float | None
    rescheduled_by_agent: int
    confirmed_by_agent: int
    attended_or_missed: int
    no_shows: int
    no_shows_avoided: float
    value: float
    cost: float
    roi_pct: float | None


async def roi(
    session: AsyncSession,
    filters: ReportFilter,
    *,
    consultation_price: float,
    monthly_cost: float,
    baseline_no_show_pct: float | None = None,
) -> Roi:
    """What the agent's work is worth against what the platform costs, for the range."""
    rows = (
        await session.execute(
            _in_range(
                select(AppointmentEvent.kind, func.count())
                .where(
                    AppointmentEvent.actor == ACTOR_PATIENT,
                    AppointmentEvent.channel.in_(AGENT_CHANNELS),
                    AppointmentEvent.kind.in_(
                        (AppointmentEventKind.RESCHEDULED, AppointmentEventKind.CONFIRMED)
                    ),
                )
                .group_by(AppointmentEvent.kind),
                filters,
            )
        )
    ).all()
    by_agent = {kind: int(count) for kind, count in rows}
    counts = await funnel(session, filters)

    attended_or_missed = counts.completed + counts.no_show
    avoided = 0.0
    if baseline_no_show_pct is not None:
        avoided = max(0.0, baseline_no_show_pct * attended_or_missed / 100 - counts.no_show)
    rescheduled = by_agent.get(AppointmentEventKind.RESCHEDULED, 0)
    days = (filters.end_date - filters.start_date).days + 1
    value = (rescheduled + avoided) * consultation_price
    cost = monthly_cost * days / 30
    return Roi(
        days=days,
        consultation_price=consultation_price,
        monthly_cost=monthly_cost,
        baseline_no_show_pct=baseline_no_show_pct,
        rescheduled_by_agent=rescheduled,
        confirmed_by_agent=by_agent.get(AppointmentEventKind.CONFIRMED, 0),
        attended_or_missed=attended_or_missed,
        no_shows=counts.no_show,
        no_shows_avoided=round(avoided, 1),
        value=round(value, 2),
        cost=round(cost, 2),
        roi_pct=None if cost <= 0 else round((value - cost) * 100 / cost, 1),
    )
