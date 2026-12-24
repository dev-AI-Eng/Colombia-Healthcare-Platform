"""The manager report, and the attendance steps that feed it.

Two things are being tested here, and the second matters more than the first.

The numbers: a funnel built from events rather than status, so an appointment
rescheduled twice and then attended is visible as both.

**The honesty of the numbers**: every percentage carries its formula, a rate
with no denominator is None rather than 0%, and a group too small to publish
is suppressed rather than rounded. A report that quietly prints 0% for a clinic
with no appointments, or a no-show rate from three patients in one barrio, is
worse than no report — it invites a decision it cannot support.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.review.reporting import _REFUSAL_DETAIL, _REFUSAL_STATUS
from src.audit.context import AuditContext
from src.core.timezones import BOGOTA
from src.scheduling import attendance, booking, reporting
from src.scheduling.attendance import Refusal, Step
from src.scheduling.events import ACTOR_PATIENT, ACTOR_STAFF
from src.scheduling.models import Appointment, AppointmentStatus, CancelledBy
from src.scheduling.reporting import FORMULAS, MIN_GROUP_SIZE, ReportFilter
from tests.integration.factories import Graph, appointment, at, create_graph, scope_client


@pytest.fixture(autouse=True)
def _audited(staff_context: AuditContext) -> AuditContext:
    return staff_context


def _filters(graph: Graph) -> ReportFilter:
    """A range wide enough to contain everything these tests create.

    Events are stamped with the real clock, appointments sit in `at()`'s anchor
    month. That month skips any month with a public holiday, so it can be
    several months out: a fixed "today plus 60 days" stopped reaching it when
    the anchor moved to February 2027, and the report counted nothing.
    """
    today = dt.datetime.now(tz=BOGOTA).date()
    return ReportFilter(
        clinic_id=graph.clinic_id,
        start_date=today - dt.timedelta(days=30),
        end_date=max(today + dt.timedelta(days=60), at(28, 23).date()),
    )


async def _booked(session: AsyncSession, graph: Graph, day: int) -> Appointment:
    row = appointment(graph, at(day, 9, 0))
    session.add(row)
    await session.flush()
    return row


# ------------------------------------------------- the attendance steps


async def test_check_in_start_end_record_their_times(session: AsyncSession) -> None:
    graph = await create_graph(session)
    row = await _booked(session, graph, 3)
    base = dt.datetime.now(tz=dt.UTC)

    for step, offset in ((Step.CHECK_IN, 0), (Step.START, 5), (Step.END, 25)):
        result = await attendance.record(
            session,
            clinic_id=graph.clinic_id,
            appointment_id=row.id,
            step=step,
            now=base + dt.timedelta(minutes=offset),
        )
        assert result.ok, (step, result.refusal)

    await session.refresh(row)
    assert row.checked_in_at is not None
    assert row.started_at is not None
    assert row.ended_at is not None
    assert row.status is AppointmentStatus.COMPLETED


async def test_starting_before_check_in_is_refused(session: AsyncSession) -> None:
    """A consultation that starts before the patient arrived would put a
    negative delay into the punctuality report."""
    graph = await create_graph(session)
    row = await _booked(session, graph, 3)

    result = await attendance.record(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=row.id,
        step=Step.START,
        now=dt.datetime.now(tz=dt.UTC),
    )
    assert not result.ok
    assert result.refusal is Refusal.NOT_ACTIVE


async def test_pressing_the_same_button_twice_is_reported_not_raised(
    session: AsyncSession,
) -> None:
    """A receptionist double-clicking has done nothing wrong."""
    graph = await create_graph(session)
    row = await _booked(session, graph, 3)
    now = dt.datetime.now(tz=dt.UTC)

    first = await attendance.record(
        session, clinic_id=graph.clinic_id, appointment_id=row.id, step=Step.CHECK_IN, now=now
    )
    second = await attendance.record(
        session, clinic_id=graph.clinic_id, appointment_id=row.id, step=Step.CHECK_IN, now=now
    )

    assert first.ok
    assert not second.ok
    assert second.refusal is Refusal.ALREADY_RECORDED


async def test_a_cancelled_appointment_cannot_be_checked_in(
    session: AsyncSession,
) -> None:
    graph = await create_graph(session)
    row = await _booked(session, graph, 3)
    await booking.cancel(session, clinic_id=graph.clinic_id, appointment_id=row.id)

    result = await attendance.record(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=row.id,
        step=Step.CHECK_IN,
        now=dt.datetime.now(tz=dt.UTC),
    )
    assert not result.ok
    assert result.refusal is Refusal.NOT_ACTIVE


@pytest.mark.parametrize(
    ("step", "becomes"),
    [
        (Step.NO_SHOW, AppointmentStatus.NO_SHOW),
        (Step.ATTENDED, AppointmentStatus.COMPLETED),
    ],
)
async def test_whether_the_patient_came_is_recorded_once_the_time_has_come(
    session: AsyncSession, step: Step, becomes: AppointmentStatus
) -> None:
    """Without times: nobody pressed the buttons, and the moment somebody answers the question
    is not when the consultation started."""
    graph = await create_graph(session)
    row = await _booked(session, graph, 3)

    async def record(now: dt.datetime) -> attendance.Result:
        return await attendance.record(
            session, clinic_id=graph.clinic_id, appointment_id=row.id, step=step, now=now
        )

    early = await record(row.during.lower - dt.timedelta(minutes=1))
    assert (early.ok, early.refusal) == (False, Refusal.TOO_EARLY)
    assert (await record(row.during.lower + dt.timedelta(hours=20))).ok

    await session.refresh(row)
    assert row.status is becomes
    assert (row.checked_in_at, row.started_at, row.ended_at) == (None, None, None)


# ------------------------------------------------------------ the funnel


async def test_the_funnel_counts_what_happened_not_what_is(
    session: AsyncSession,
) -> None:
    """The reason ADR-14 exists.

    This appointment was rescheduled and then its replacement was cancelled.
    Current status says `rescheduled` and `cancelled`; the funnel has to show
    both the move and the cancellation, because a manager asking "how often do
    we move appointments" cannot read that off a status column.
    """
    # `hours=True`: `reschedule` now refuses a destination the doctor does not
    # work, so a test that moves an appointment needs the doctor to have a
    # schedule. The tests here that only insert rows do not.
    graph = await create_graph(session, hours=True)
    row = await _booked(session, graph, 3)

    moved = await booking.reschedule(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=row.id,
        start=at(5, 11, 0),
        end=at(5, 11, 20),
    )
    assert moved.appointment is not None
    await booking.cancel(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=moved.appointment.id,
        actor=ACTOR_PATIENT,
    )

    counts = await reporting.funnel(session, _filters(graph))
    assert counts.rescheduled == 1
    assert counts.cancelled == 1


async def test_every_percentage_carries_its_formula(session: AsyncSession) -> None:
    """Rev3 requires the formula printed on the report.

    "No-show %" has at least three defensible denominators, and a manager
    comparing months needs to know it means the same thing both times.
    """
    graph = await create_graph(session)
    await _booked(session, graph, 3)

    report = await reporting.summary(session, _filters(graph))

    assert set(report.percentages) == set(report.formulas)
    for name, formula in FORMULAS.items():
        assert report.formulas[name] == formula
        assert "÷" in formula, f"{name} does not state its denominator"


async def test_a_rate_with_no_denominator_is_none_not_zero(
    session: AsyncSession,
) -> None:
    """A clinic with no appointments has no no-show rate. Printing 0% would
    read as perfect attendance."""
    graph = await create_graph(session)

    report = await reporting.summary(session, _filters(graph))

    assert report.funnel.scheduled == 0
    assert report.percentages["no_show_pct"] is None
    assert report.percentages["compliance_pct"] is None


async def test_compliance_counts_appointments_nobody_touched(
    session: AsyncSession,
) -> None:
    """The denominator is appointments in the range, not appointments with
    events. A join would drop exactly the rows that make compliance meaningful:
    the ones where nothing happened."""
    graph = await create_graph(session)
    for day in (3, 5, 7):
        await _booked(session, graph, day)

    counts = await reporting.funnel(session, _filters(graph))
    assert counts.scheduled == 3
    assert counts.completed == 0
    assert counts.percentages()["compliance_pct"] == 0.0


async def test_cancellations_split_by_who_cancelled(session: AsyncSession) -> None:
    """ "Patients cancel 30%" and "we cancel 30%" are different problems."""
    graph = await create_graph(session)
    theirs = await _booked(session, graph, 3)
    ours = await _booked(session, graph, 5)

    await booking.cancel(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=theirs.id,
        reason="patient_request",
        actor=ACTOR_PATIENT,
    )
    await booking.cancel(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=ours.id,
        reason="doctor_unavailable",
        actor=ACTOR_STAFF,
    )

    reasons = await reporting.cancellation_reasons(session, _filters(graph))
    by_actor = {(r.reason, r.actor): r.count for r in reasons}
    assert by_actor[("patient_request", ACTOR_PATIENT)] == 1
    assert by_actor[("doctor_unavailable", ACTOR_STAFF)] == 1


async def test_a_rate_counts_only_the_appointments_of_its_period(session: AsyncSession) -> None:
    """Every figure is about the appointments dated in the range, whenever their events were
    recorded. Counting events by when they happened over appointments by their date put a
    cancellation made today for an appointment of another month into this month's rate, and
    the client's demo showed "Cancelación 1300%". Each appointment has at most one cancelled,
    completed or no-show event, so with both sides on the same appointments no rate passes 100.
    """
    graph = await create_graph(session)
    inside = await _booked(session, graph, 3)
    outside = await _booked(session, graph, 5)
    for row in (inside, outside):
        await booking.cancel(
            session, clinic_id=graph.clinic_id, appointment_id=row.id, actor=ACTOR_PATIENT
        )

    day = inside.during.lower.astimezone(BOGOTA).date()
    filters = ReportFilter(clinic_id=graph.clinic_id, start_date=day, end_date=day)
    summary = await reporting.summary(session, filters)

    assert summary.funnel.scheduled == 1
    assert summary.funnel.cancelled == 1
    assert summary.percentages["cancellation_pct"] == 100.0
    rows, total = await reporting.detail(session, filters, figure="cancelled")
    assert total == len(rows) == 1
    assert rows[0].appointment_id == inside.id


async def test_the_funnel_is_isolated_per_clinic(session: AsyncSession) -> None:
    """Row-level security (§7). One clinic's funnel must not contain
    another's rows."""
    from src.core.tenancy import ClinicScope, apply_clinic_scope

    first = await create_graph(session, name="Clínica Uno")
    row = await _booked(session, first, 3)
    await booking.cancel(session, clinic_id=first.clinic_id, appointment_id=row.id)
    await session.flush()

    second = await create_graph(session, name="Clínica Dos")
    await apply_clinic_scope(session, ClinicScope(clinic_id=second.clinic_id))

    counts = await reporting.funnel(session, _filters(second))
    assert counts.cancelled == 0
    assert counts.scheduled == 0


def test_the_suppression_threshold_is_defensible() -> None:
    """Below five, a neighbourhood rate is noise and it also identifies
    people: "2 of 3 missed" in a small barrio names them."""
    assert MIN_GROUP_SIZE >= 5


def test_every_step_is_fully_declared() -> None:
    """Adding a `Step` without its table entries is a KeyError at runtime.

    That is exactly how `NO_SHOW` shipped broken for an hour: it was in the
    enum, in `_EVENT` and in `_ALLOWED_FROM`, and missing from `_REQUIRES`, so
    the one path that used it raised. Checked here because a mapping that must
    be exhaustive and is not is invisible until a user finds it.
    """
    from src.scheduling.attendance import _ALLOWED_FROM, _BECOMES, _EVENT, _REQUIRES, Step

    for table, name in (
        (_EVENT, "_EVENT"),
        (_REQUIRES, "_REQUIRES"),
        (_ALLOWED_FROM, "_ALLOWED_FROM"),
        (_BECOMES, "_BECOMES"),
    ):
        missing = [step.value for step in Step if step not in table]
        assert not missing, f"{name} is missing {missing}"
    assert set(_REFUSAL_STATUS) == set(_REFUSAL_DETAIL) == set(Refusal)


# ------------------------------------------- specialty, drill-down, doctors, ROI


async def _second_doctor(session: AsyncSession, graph: Graph, specialty: str) -> Graph:
    """Another doctor in the same clinic, sharing everything else."""
    from dataclasses import replace

    from src.registry.models import Doctor

    doctor = Doctor(clinic_id=graph.clinic_id, full_name="Óscar Ríos", specialty=specialty)
    session.add(doctor)
    await session.flush()
    return replace(graph, doctor_id=doctor.id)


async def test_the_specialty_filter_narrows_every_figure(session: AsyncSession) -> None:
    """Rev3 names three filters: doctor, specialty and site. Specialty was
    declared and never applied, so every figure ignored it."""
    graph = await create_graph(session)
    pediatrics = await _second_doctor(session, graph, "Pediatría")
    await _booked(session, graph, 3)
    child = await _booked(session, pediatrics, 5)
    await booking.cancel(session, clinic_id=graph.clinic_id, appointment_id=child.id)

    narrowed = replace_filter(_filters(graph), specialty="Pediatría")
    counts = await reporting.funnel(session, narrowed)
    assert (counts.scheduled, counts.cancelled) == (1, 1)
    general = await reporting.funnel(
        session, replace_filter(_filters(graph), specialty="Medicina General")
    )
    assert (general.scheduled, general.cancelled) == (1, 0)
    assert [row.doctor_name for row in await reporting.doctors(session, narrowed)] == ["Óscar Ríos"]


def replace_filter(filters: ReportFilter, **changes: object) -> ReportFilter:
    from dataclasses import replace

    return replace(filters, **changes)  # type: ignore[arg-type]


@pytest.mark.parametrize("figure", reporting.FIGURES)
async def test_the_list_behind_a_figure_has_exactly_that_many_rows(
    session: AsyncSession, figure: str
) -> None:
    """Rev3: the detailed list is reached by drilling into any summary figure.
    Opening "cancelled: 2" must list two lines, not one per appointment: this
    appointment was cancelled, and its replacement was cancelled again."""
    graph = await create_graph(session, hours=True)
    first = await _booked(session, graph, 3)
    await _booked(session, graph, 7)
    moved = await booking.reschedule(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=first.id,
        start=at(5, 11),
        end=at(5, 11, 20),
    )
    assert moved.appointment is not None
    await booking.cancel(session, clinic_id=graph.clinic_id, appointment_id=moved.appointment.id)

    counts = dataclasses.asdict(await reporting.funnel(session, _filters(graph)))
    rows, total = await reporting.detail(session, _filters(graph), figure=figure, limit=None)

    assert total == counts[figure] == len(rows)


async def test_a_deleted_patient_leaves_the_line_but_not_the_person(
    session: AsyncSession,
) -> None:
    """Soft deletion (§7) and the figure's count both hold: the row stays, so
    the list still adds up, and the patient's details are gone from it."""
    from src.registry.models import Patient

    graph = await create_graph(session)
    await _booked(session, graph, 3)
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.deleted_at = dt.datetime.now(tz=dt.UTC)
    await session.flush()

    rows, total = await reporting.detail(session, _filters(graph), figure="scheduled")
    assert total == 1
    assert rows[0].patient is None


async def test_the_doctor_report_says_who_cancelled(session: AsyncSession) -> None:
    """The client's package: patient, doctor or clinic. A patient cancelling for
    themselves is the patient's side whatever else is said; a staff
    cancellation that did not say stays "unstated", never guessed."""
    graph = await create_graph(session)
    rows = [await _booked(session, graph, day) for day in (3, 5, 7, 9)]
    await booking.cancel(
        session, clinic_id=graph.clinic_id, appointment_id=rows[0].id, actor=ACTOR_PATIENT
    )
    await booking.cancel(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=rows[1].id,
        cancelled_by=CancelledBy.DOCTOR,
    )
    await booking.cancel(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=rows[2].id,
        cancelled_by=CancelledBy.CLINIC,
    )
    await booking.cancel(session, clinic_id=graph.clinic_id, appointment_id=rows[3].id)

    (row,) = await reporting.doctors(session, _filters(graph))
    assert row.cancelled_by == {"patient": 1, "doctor": 1, "clinic": 1, "unstated": 1}
    assert row.cancelled == 4


async def test_a_day_counts_as_worked_only_on_recorded_attendance(
    session: AsyncSession,
) -> None:
    """Three days with appointments; attendance recorded on two of them, and
    one of those two only by Check-in. The third day is scheduled, not worked:
    a day nobody recorded is not invented. Two appointments on one day are one
    day. The evening one is checked in at 7:30 p.m. Colombian time, which is
    the next day in UTC, and still counts on its own day."""
    graph = await create_graph(session)
    morning = await _booked(session, graph, 3)
    morning.status = AppointmentStatus.COMPLETED
    evening = appointment(graph, at(3, 19, 30))
    evening.checked_in_at = at(3, 19, 25)
    session.add(evening)
    arrived = await _booked(session, graph, 5)
    arrived.checked_in_at = at(5, 8, 55)
    await _booked(session, graph, 7)
    await session.flush()

    (row,) = await reporting.doctors(session, _filters(graph))
    assert (row.scheduled, row.days_scheduled, row.days_worked) == (4, 3, 2)


async def test_roi_is_its_components_and_nothing_else(session: AsyncSession) -> None:
    """Every number of the calculator recomputed here by hand. Two reschedules
    by the patient with the agent count; one at the front desk does not."""
    from src.scheduling.events import CHANNEL_WHATSAPP, record_event
    from src.scheduling.models import AppointmentEventKind

    graph = await create_graph(session)
    rows = [await _booked(session, graph, day) for day in (3, 5, 7, 9, 11)]
    for row, actor in zip(rows[:3], (ACTOR_PATIENT, ACTOR_PATIENT, ACTOR_STAFF), strict=True):
        await record_event(
            session,
            appointment=row,
            kind=AppointmentEventKind.RESCHEDULED,
            actor=actor,
            channel=CHANNEL_WHATSAPP,
        )
    for row, kind in zip(
        rows[3:],
        (AppointmentEventKind.COMPLETED, AppointmentEventKind.NO_SHOW),
        strict=True,
    ):
        await record_event(
            session, appointment=row, kind=kind, actor=ACTOR_STAFF, channel=CHANNEL_WHATSAPP
        )

    filters = _filters(graph)
    result = await reporting.roi(
        session,
        filters,
        consultation_price=60_000,
        monthly_cost=300_000,
        baseline_no_show_pct=80,
    )
    days = (filters.end_date - filters.start_date).days + 1
    avoided = max(0.0, 80 * 2 / 100 - 1)  # 0.6 of a no-show avoided
    value = (2 + avoided) * 60_000
    cost = 300_000 * days / 30
    assert result.rescheduled_by_agent == 2
    assert result.no_shows_avoided == round(avoided, 1)
    assert result.value == round(value, 2)
    assert result.cost == round(cost, 2)
    assert result.roi_pct == round((value - cost) * 100 / cost, 1)

    without_baseline = await reporting.roi(
        session, filters, consultation_price=60_000, monthly_cost=0
    )
    assert without_baseline.no_shows_avoided == 0
    assert without_baseline.roi_pct is None


async def test_the_call_list_looks_ahead_and_drops_a_moved_appointment(
    session: AsyncSession, client: TestClient
) -> None:
    """It ended today by default, so the appointments still worth a call never showed, and
    a rescheduled one was listed as cancelled."""
    graph = await create_graph(session)
    today = dt.datetime.now(tz=BOGOTA).replace(hour=9, minute=0, second=0, microsecond=0)
    rows = []
    for days, status in ((3, "scheduled"), (4, "rescheduled"), (5, "cancelled"), (-3, "scheduled")):
        row = appointment(graph, today + dt.timedelta(days=days))
        row.status = AppointmentStatus(status)
        session.add(row)
        rows.append(row)
    await session.commit()

    listed = scope_client(client, graph).get("/review/reports/follow-up").json()["items"]
    assert [(r["appointment_id"], r["response"]) for r in listed] == [
        (str(rows[0].id), "not_yet_reminded"),
        (str(rows[2].id), "cancelled"),
    ]
    one = client.get("/review/reports/follow-up", params={"response": "cancelled", "limit": 1})
    assert [r["appointment_id"] for r in one.json()["items"]] == [str(rows[2].id)]
    second = client.get("/review/reports/follow-up", params={"limit": 1, "offset": 1}).json()
    assert ([r["appointment_id"] for r in second["items"]], second["total"]) == (
        [str(rows[2].id)],
        2,
    )
    other = client.get("/review/reports/follow-up", params={"patient_id": str(uuid.uuid4())})
    assert other.json()["total"] == 0
