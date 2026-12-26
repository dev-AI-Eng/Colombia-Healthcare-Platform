"""Attendance actions and management reports over HTTP (M4).

Two groups of routes, both thin shells over `src.scheduling`:

**Attendance** — the Check-in / Start / End / No-show buttons Rev3 names.
Every refusal maps to a status code a screen can act on rather than to a
generic 400: a stale screen, a double click and the buttons pressed out of
order are three different things a receptionist needs told apart.

**Reports** — the summary panel, the geographic no-show view, doctor
punctuality, and the follow-up list the client asked for. Masking is decided
here rather than in `reporting.py` (ADR-13), because a reporting module that
also masked would be two places deciding one thing.

Every report view is audit-logged. Rev3 requires it, and the reason is that a
report *is* patient data in aggregate: a no-show list by neighbourhood is a
disclosure even though no single row is a patient record.

Attendance and the follow-up list are for all staff. The rest is management
reporting, which the contract limits to the clinic's administrator: it is on
`admin_router`, and `review/__init__.py` mounts that one behind the role.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Response, status
from pydantic import BaseModel, Field, model_validator

from src.api.dependencies import ClinicScopeDep, Day, SessionDep, download
from src.api.review.export_i18n import set_export_locale, t, tr
from src.api.review.live import TOPIC_APPOINTMENTS, notify
from src.api.review.masking import mask_email, mask_tail
from src.api.review.schemas import Page, to_page
from src.audit.context import AccessAction
from src.audit.service import Access, record_access
from src.core import tabular
from src.core.timezones import BOGOTA
from src.scheduling import attendance, reporting
from src.scheduling.attendance import Refusal, Step
from src.scheduling.models import CancelledBy
from src.scheduling.reporting import FORMULAS, MIN_GROUP_SIZE, ReportFilter

router = APIRouter()
admin_router = APIRouter()

#: Refusal to status code. Each one is a different thing to tell a
#: receptionist, so each gets its own code rather than a shared 400.
_REFUSAL_STATUS: dict[Refusal, int] = {
    Refusal.NOT_FOUND: status.HTTP_404_NOT_FOUND,
    # The appointment exists but is cancelled, completed or missed. A conflict
    # rather than a not-found: the row is there, the action is not available.
    Refusal.NOT_ACTIVE: status.HTTP_409_CONFLICT,
    Refusal.OUT_OF_ORDER: status.HTTP_409_CONFLICT,
    Refusal.TOO_EARLY: status.HTTP_409_CONFLICT,
    # Already recorded. Also a conflict, and deliberately not an error the
    # screen shows in red: pressing twice is not a mistake worth alarming
    # anybody about.
    Refusal.ALREADY_RECORDED: status.HTTP_409_CONFLICT,
}

_REFUSAL_DETAIL: dict[Refusal, str] = {
    Refusal.NOT_FOUND: "No existe una cita con ese id en esta clínica.",
    Refusal.NOT_ACTIVE: "Esa cita ya está cancelada, completada o marcada como no asistida.",
    Refusal.OUT_OF_ORDER: "Falta un paso anterior: registre primero la llegada del paciente.",
    Refusal.ALREADY_RECORDED: "Ese paso ya estaba registrado.",
    Refusal.TOO_EARLY: "Esa cita todavía no ha empezado.",
}


class AttendanceOut(BaseModel):
    """What was recorded, so a screen can show it without re-reading."""

    appointment_id: uuid.UUID
    status: str
    checked_in_at: dt.datetime | None
    started_at: dt.datetime | None
    ended_at: dt.datetime | None


class RangeIn(BaseModel):
    """A date range and the optional narrowing, as query parameters.

    Validated as a pair: a range whose end precedes its start is a mistake
    worth refusing rather than silently returning nothing, because an empty
    report reads as "no appointments" instead of "you asked wrongly".
    """

    # Defaulted to the last 30 days rather than required. A manager opening
    # the panel should see this month without choosing dates first, and a
    # required range means every caller -- including the audit-coverage test --
    # has to know the shape before it can ask anything at all.
    start_date: Day = Field(
        default_factory=lambda: dt.datetime.now(tz=BOGOTA).date() - dt.timedelta(days=30)
    )
    end_date: Day = Field(default_factory=lambda: dt.datetime.now(tz=BOGOTA).date())
    doctor_id: uuid.UUID | None = None
    location_id: uuid.UUID | None = None
    #: The doctor's specialty as the clinic writes it ("Pediatría").
    specialty: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def _ordered(self) -> RangeIn:
        if self.end_date < self.start_date:
            raise ValueError("end_date must not precede start_date")
        return self


class FollowUpIn(RangeIn):
    """The follow-up list's filters.

    Extends `RangeIn` rather than sitting beside it as separate parameters:
    FastAPI stops expanding a flattened model's fields when a sibling query
    parameter is declared next to it, and then demands `filters` itself as one
    opaque argument.

    Unlike the reports it looks ahead: today and the 30 days after it. A list of people
    to call about their appointment that ends today shows nobody who can still be called.
    """

    start_date: dt.date = Field(default_factory=lambda: dt.datetime.now(tz=BOGOTA).date())
    end_date: dt.date = Field(
        default_factory=lambda: dt.datetime.now(tz=BOGOTA).date() + dt.timedelta(days=30)
    )
    response: Literal["confirmed", "cancelled", "no_response", "not_yet_reminded"] | None = None
    patient_id: uuid.UUID | None = None
    limit: int = Field(default=200, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class FunnelOut(BaseModel):
    offered: int
    confirmed: int
    rescheduled: int
    cancelled: int
    no_show: int
    completed: int
    scheduled: int


class CancellationOut(BaseModel):
    reason: str
    actor: str
    count: int


class SummaryOut(BaseModel):
    """The summary panel.

    `formulas` travels with the numbers rather than living in the frontend,
    because Rev3 requires each formula printed on the report and a copy in the
    UI is a copy that can drift from the SQL.
    """

    funnel: FunnelOut
    percentages: dict[str, float | None]
    formulas: dict[str, str]
    cancellations: list[CancellationOut]


class ZoneOut(BaseModel):
    municipality_divipola: str | None
    neighborhood: str | None
    appointments: int
    no_shows: int
    no_show_pct: float | None
    suppressed: bool


class ZoneReportOut(BaseModel):
    """The geographic view, with its suppression stated.

    `suppressed_groups` and `minimum_group_size` are returned so the screen can
    say "three groups hidden because they were too small". A reader who cannot
    see that data was withheld reads the rest as complete.
    """

    rows: list[ZoneOut]
    suppressed_groups: int
    minimum_group_size: int


class PunctualityOut(BaseModel):
    doctor_id: uuid.UUID
    doctor_name: str
    total: int
    recorded_start: int
    recorded_end: int
    mean_start_delay_minutes: float | None
    mean_overrun_minutes: float | None
    start_coverage_pct: float | None
    end_coverage_pct: float | None


class FollowUpOut(BaseModel):
    """One appointment needing a decision, masked as /review/patients is.

    The client's request: a list staff can work through. `response` is the
    column that matters -- "no response" is the follow-up list, and it is only
    answerable because the appointment records whether a reminder was sent.
    """

    appointment_id: uuid.UUID
    patient_id: uuid.UUID
    patient_name: str
    starts_at: dt.datetime
    doctor_name: str
    response: str
    reminded: bool


async def _audit_report(
    session: SessionDep, *, clinic_id: uuid.UUID, view: str, filters: RangeIn
) -> None:
    """Record that a report was viewed.

    A report is patient data in aggregate: a no-show table by neighbourhood
    discloses something about the people in it even though no row is a patient
    record. The entry names the view and its filters rather than a patient,
    because there is no single patient to name.
    """
    await record_access(
        session,
        AccessAction.READ,
        Access(
            resource=f"reports/{view}",
            resource_id=f"{filters.start_date}..{filters.end_date}",
            patient_id=None,
        ),
    )


def _to_filter(clinic_id: uuid.UUID, body: RangeIn) -> ReportFilter:
    return ReportFilter(
        clinic_id=clinic_id,
        start_date=body.start_date,
        end_date=body.end_date,
        doctor_id=body.doctor_id,
        location_id=body.location_id,
        specialty=body.specialty,
    )


# ------------------------------------------------------------- attendance


@router.post(
    "/appointments/{appointment_id}/attendance/{step}",
    response_model=AttendanceOut,
    summary="Record check-in, start, end, attended or no-show",
    responses={
        404: {"description": "No appointment with that id in this clinic."},
        409: {"description": "Already recorded, out of order, or no longer active."},
    },
)
async def record_attendance(
    session: SessionDep,
    scope: ClinicScopeDep,
    appointment_id: uuid.UUID,
    step: Step,
) -> AttendanceOut:
    """One button press.

    The time is the server's, not the caller's. A client-supplied timestamp
    would let a late entry be backdated, and the punctuality report exists
    precisely to measure lateness.
    """
    result = await attendance.record(
        session,
        clinic_id=scope.clinic_id,
        appointment_id=appointment_id,
        step=step,
        now=dt.datetime.now(tz=dt.UTC),
    )
    if not result.ok or result.appointment is None:
        refusal = result.refusal or Refusal.NOT_FOUND
        raise HTTPException(_REFUSAL_STATUS[refusal], _REFUSAL_DETAIL[refusal])

    row = result.appointment
    # Check-in, start, end and no-show all change what the follow-up list and
    # the funnel show, so an open dashboard is told.
    notify(scope.clinic_id, TOPIC_APPOINTMENTS)
    return AttendanceOut(
        appointment_id=row.id,
        status=row.status.value,
        checked_in_at=row.checked_in_at,
        started_at=row.started_at,
        ended_at=row.ended_at,
    )


# ---------------------------------------------------------------- reports


@admin_router.get(
    "/reports/summary",
    response_model=SummaryOut,
    summary="Appointment funnel and rates for a date range",
)
async def report_summary(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[RangeIn, Query()],
) -> SummaryOut:
    """The funnel, the four rates, and the formula behind each."""
    await _audit_report(session, clinic_id=scope.clinic_id, view="summary", filters=filters)
    report = await reporting.summary(session, _to_filter(scope.clinic_id, filters))

    return SummaryOut(
        funnel=FunnelOut(
            offered=report.funnel.offered,
            confirmed=report.funnel.confirmed,
            rescheduled=report.funnel.rescheduled,
            cancelled=report.funnel.cancelled,
            no_show=report.funnel.no_show,
            completed=report.funnel.completed,
            scheduled=report.funnel.scheduled,
        ),
        percentages=report.percentages,
        formulas=dict(FORMULAS),
        cancellations=[
            CancellationOut(reason=c.reason, actor=c.actor, count=c.count)
            for c in report.cancellations
        ],
    )


@admin_router.get(
    "/reports/zones",
    response_model=ZoneReportOut,
    summary="No-show rate by municipality and neighbourhood",
)
async def report_zones(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[RangeIn, Query()],
) -> ZoneReportOut:
    """The geographic view, with small groups suppressed.

    No map and no distance calculation, per Rev3. A map of patients by
    neighbourhood is a re-identification surface, and the clinic's question is
    "where are we losing people", which a table answers.
    """
    await _audit_report(session, clinic_id=scope.clinic_id, view="zones", filters=filters)
    rows = await reporting.zones(session, _to_filter(scope.clinic_id, filters))

    return ZoneReportOut(
        rows=[
            ZoneOut(
                municipality_divipola=row.municipality_divipola,
                neighborhood=row.neighborhood,
                appointments=row.appointments,
                no_shows=row.no_shows,
                no_show_pct=row.no_show_pct,
                suppressed=row.suppressed,
            )
            for row in rows
        ],
        suppressed_groups=sum(1 for row in rows if row.suppressed),
        minimum_group_size=MIN_GROUP_SIZE,
    )


@admin_router.get(
    "/reports/punctuality",
    response_model=list[PunctualityOut],
    summary="Start delay and overrun per doctor, with recording coverage",
)
async def report_punctuality(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[RangeIn, Query()],
) -> list[PunctualityOut]:
    """Delay and overrun, and how much of the data they rest on.

    The coverage is not decoration. A clinic that records start times for four
    appointments in ninety produces a mean that describes those four, and a
    manager shown the mean without the coverage will read it as the doctor.
    """
    await _audit_report(session, clinic_id=scope.clinic_id, view="punctuality", filters=filters)
    rows = await reporting.punctuality(session, _to_filter(scope.clinic_id, filters))

    return [
        PunctualityOut(
            doctor_id=row.doctor_id,
            doctor_name=row.doctor_name,
            total=row.total,
            recorded_start=row.recorded_start,
            recorded_end=row.recorded_end,
            mean_start_delay_minutes=row.mean_start_delay_minutes,
            mean_overrun_minutes=row.mean_overrun_minutes,
            start_coverage_pct=row.start_coverage_pct,
            end_coverage_pct=row.end_coverage_pct,
        )
        for row in rows
    ]


@router.get(
    "/reports/follow-up",
    response_model=Page[FollowUpOut],
    summary="Who confirmed, cancelled, or has not answered",
)
async def report_follow_up(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[FollowUpIn, Query()],
) -> Page[FollowUpOut]:
    """The follow-up list.

    `no_response` is the one that fills slots, and it is only answerable
    because the appointment records whether a reminder went out: a `scheduled`
    appointment might mean "we asked and they went quiet" or "we have not asked
    yet", and those need different actions from a receptionist.

    Names are shown; identifiers are not. Staff ringing a patient need the name
    to know who they are calling, and the number comes from the patient's own
    record where unmasking it is audited as a disclosure (ADR-13).
    """
    await _audit_report(session, clinic_id=scope.clinic_id, view="follow-up", filters=filters)
    found = await reporting.follow_up(
        session,
        _to_filter(scope.clinic_id, filters),
        response=filters.response,
        patient_id=filters.patient_id,
        limit=filters.limit,
        offset=filters.offset,
    )
    return to_page(
        found,
        [
            FollowUpOut(
                appointment_id=row.appointment_id,
                patient_id=row.patient_id,
                patient_name=row.patient_name,
                starts_at=row.starts_at,
                doctor_name=row.doctor_name,
                response=row.response,
                reminded=row.reminded,
            )
            for row in found.items
        ],
    )


# ------------------------------------------------- drill-down, doctors, ROI

Figure = Literal[
    "scheduled", "offered", "confirmed", "rescheduled", "cancelled", "no_show", "completed"
]


class DetailIn(RangeIn):
    figure: Figure = "scheduled"
    limit: int = Field(default=100, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class DetailOut(BaseModel):
    """One line behind a summary figure, masked exactly as /review/patients is.

    The name is shown; the document, phone and email are masked (ADR-13). Full
    identifiers leave only through M5's controlled export.
    """

    appointment_id: uuid.UUID
    starts_at: dt.datetime
    status: str
    doctor_name: str
    #: None when the patient has been deleted since: the line stays, the person does not.
    patient_id: uuid.UUID | None
    patient_name: str | None
    document_type: str | None
    document_number_masked: str | None
    phone_masked: str | None
    email_masked: str | None
    event: str | None
    occurred_at: dt.datetime | None
    actor: str | None
    channel: str | None
    reason: str | None
    cancelled_by: str | None


class DetailPageOut(BaseModel):
    figure: str
    #: Every row behind the figure, so the screen can show "12 of 12".
    total: int
    rows: list[DetailOut]


class DoctorOut(BaseModel):
    doctor_id: uuid.UUID
    doctor_name: str
    specialty: str
    scheduled: int
    completed: int
    no_show: int
    cancelled: int
    #: patient, doctor, clinic and unstated.
    cancelled_by: dict[str, int]
    days_scheduled: int
    days_worked: int


class DoctorReportOut(BaseModel):
    rows: list[DoctorOut]
    formulas: dict[str, str]


class RoiIn(RangeIn):
    consultation_price: float = Field(ge=0, description="Average price of a consultation, COP.")
    monthly_cost: float = Field(ge=0, description="What the platform costs a month, COP.")
    baseline_no_show_pct: float | None = Field(
        default=None,
        ge=0,
        le=100,
        description="The clinic's no-show rate before the platform. Left out, none is avoided.",
    )


class RoiOut(BaseModel):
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
    formulas: dict[str, str]


def _detail_out(row: reporting.DetailRow) -> DetailOut:
    patient = row.patient
    return DetailOut(
        appointment_id=row.appointment_id,
        starts_at=row.starts_at,
        status=row.status,
        doctor_name=row.doctor_name,
        patient_id=patient.id if patient else None,
        patient_name=f"{patient.given_names} {patient.family_names}".strip() if patient else None,
        document_type=patient.document_type if patient else None,
        document_number_masked=mask_tail(patient.document_number) if patient else None,
        phone_masked=mask_tail(patient.phone_e164) if patient else None,
        email_masked=mask_email(patient.email) if patient else None,
        event=row.event,
        occurred_at=row.occurred_at,
        actor=row.actor,
        channel=row.channel,
        reason=row.reason,
        cancelled_by=row.cancelled_by,
    )


def _doctor_out(row: reporting.DoctorRow) -> DoctorOut:
    return DoctorOut(
        doctor_id=row.doctor_id,
        doctor_name=row.doctor_name,
        specialty=row.specialty,
        scheduled=row.scheduled,
        completed=row.completed,
        no_show=row.no_show,
        cancelled=row.cancelled,
        cancelled_by=row.cancelled_by,
        days_scheduled=row.days_scheduled,
        days_worked=row.days_worked,
    )


@admin_router.get(
    "/reports/appointments",
    response_model=DetailPageOut,
    summary="The appointments behind one summary figure, masked",
)
async def report_detail(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[DetailIn, Query()],
) -> DetailPageOut:
    """Drill into a figure of the summary: one line per event it counted.

    `total` equals the figure on the summary for the same filters, because both
    are counted by the same query narrowing.
    """
    await _audit_report(session, clinic_id=scope.clinic_id, view="appointments", filters=filters)
    rows, total = await reporting.detail(
        session,
        _to_filter(scope.clinic_id, filters),
        figure=filters.figure,
        limit=filters.limit,
        offset=filters.offset,
    )
    return DetailPageOut(figure=filters.figure, total=total, rows=[_detail_out(r) for r in rows])


@admin_router.get(
    "/reports/doctors",
    response_model=DoctorReportOut,
    summary="Per doctor: scheduled, attended, no-shows, who cancelled, days worked",
)
async def report_doctors(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[RangeIn, Query()],
) -> DoctorReportOut:
    await _audit_report(session, clinic_id=scope.clinic_id, view="doctors", filters=filters)
    rows = await reporting.doctors(session, _to_filter(scope.clinic_id, filters))
    return DoctorReportOut(
        rows=[_doctor_out(row) for row in rows], formulas=dict(reporting.DOCTOR_FORMULAS)
    )


@admin_router.get(
    "/reports/roi",
    response_model=RoiOut,
    summary="What the agent's work is worth against what the platform costs",
)
async def report_roi(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[RoiIn, Query()],
) -> RoiOut:
    """The ROI calculator. The clinic gives its prices; every component is returned."""
    await _audit_report(session, clinic_id=scope.clinic_id, view="roi", filters=filters)
    result = await reporting.roi(
        session,
        _to_filter(scope.clinic_id, filters),
        consultation_price=filters.consultation_price,
        monthly_cost=filters.monthly_cost,
        baseline_no_show_pct=filters.baseline_no_show_pct,
    )
    return RoiOut(**dataclasses.asdict(result), formulas=dict(reporting.ROI_FORMULAS))


# --------------------------------------------------------------- downloads

#: Spanish labels for what the files print. A manager reads the file, not the API.
_FIGURE_ES: dict[str, str] = {
    "scheduled": "Agendadas",
    "offered": "Ofrecidas",
    "confirmed": "Confirmadas",
    "rescheduled": "Reprogramadas",
    "cancelled": "Canceladas",
    "no_show": "No asistió",
    "completed": "Completadas",
}
_PCT_ES: dict[str, str] = {
    "confirmation_pct": "Confirmación %",
    "cancellation_pct": "Cancelación %",
    "no_show_pct": "Inasistencia %",
    "compliance_pct": "Cumplimiento %",
}
_SIDE_ES: dict[str, str] = {
    "patient": "paciente",
    "doctor": "médico",
    "clinic": "clínica",
    reporting.UNSTATED: "sin indicar",
}


class SummaryExportIn(RangeIn):
    format: Literal["xlsx", "pdf"] = "xlsx"
    locale: Literal["es", "en"] = "es"


class DetailExportIn(RangeIn):
    figure: Figure = "scheduled"
    format: Literal["xlsx", "csv"] = "xlsx"
    locale: Literal["es", "en"] = "es"


def _head(*labels: str) -> list[tabular.Cell]:
    """A header row, typed as a row of cells so it concatenates with data rows."""
    return [t(label) for label in labels]


def _local(moment: dt.datetime | None) -> str | None:
    return None if moment is None else moment.astimezone(BOGOTA).strftime("%Y-%m-%d %H:%M")


def _filters_line(filters: RangeIn) -> str:
    narrowed = [
        f"{tr(label, english)}: {value}"
        for label, english, value in (
            ("médico", "doctor", filters.doctor_id),
            ("sede", "location", filters.location_id),
            ("especialidad", "specialty", filters.specialty),
        )
        if value is not None
    ]
    span = tr(
        f"Del {filters.start_date} al {filters.end_date}",
        f"From {filters.start_date} to {filters.end_date}",
    )
    return span + (f" ({', '.join(narrowed)})" if narrowed else "")


@admin_router.get(
    "/reports/summary/export",
    summary="Download the summary, the doctor report and punctuality as Excel or PDF",
    response_class=Response,
)
async def export_summary(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[SummaryExportIn, Query()],
) -> Response:
    """The summary panel as a file, with every formula printed beside its figure."""
    set_export_locale(filters.locale)
    await _audit_report(
        session, clinic_id=scope.clinic_id, view=f"summary.{filters.format}", filters=filters
    )
    narrowed = _to_filter(scope.clinic_id, filters)
    report = await reporting.summary(session, narrowed)
    doctors = await reporting.doctors(session, narrowed)
    punctual = await reporting.punctuality(session, narrowed)

    funnel = dataclasses.asdict(report.funnel)
    counts: list[list[tabular.Cell]] = [_head("Cifra", "Cantidad")] + [
        [t(_FIGURE_ES[key]), funnel[key]] for key in _FIGURE_ES
    ]
    rates: list[list[tabular.Cell]] = [_head("Indicador", "Valor", "Fórmula")] + [
        [t(_PCT_ES[key]), value, t(FORMULAS[key])] for key, value in report.percentages.items()
    ]
    cancellations: list[list[tabular.Cell]] = [_head("Motivo", "Quién", "Cantidad")] + [
        [c.reason, c.actor, c.count] for c in report.cancellations
    ]
    sides = [*(member.value for member in CancelledBy), reporting.UNSTATED]
    doctor_rows: list[list[tabular.Cell]] = [
        _head(
            "Médico",
            "Especialidad",
            "Agendadas",
            "Completadas",
            "No asistió",
            *(f"Canceladas por {_SIDE_ES[side]}" for side in sides),
            "Días agendados",
            "Días trabajados",
        )
    ] + [
        [
            d.doctor_name,
            d.specialty,
            d.scheduled,
            d.completed,
            d.no_show,
            *(d.cancelled_by[side] for side in sides),
            d.days_scheduled,
            d.days_worked,
        ]
        for d in doctors
    ]
    punctuality_rows: list[list[tabular.Cell]] = [
        _head(
            "Médico",
            "Citas",
            "Inicio registrado %",
            "Retraso medio (min)",
            "Sobretiempo medio (min)",
        )
    ] + [
        [
            p.doctor_name,
            p.total,
            p.start_coverage_pct,
            p.mean_start_delay_minutes,
            p.mean_overrun_minutes,
        ]
        for p in punctual
    ]
    stem = f"resumen_{filters.start_date}_{filters.end_date}"

    if filters.format == "xlsx":
        title = tr("Resumen de citas", "Appointment summary")
        header: list[list[tabular.Cell]] = [[title], [_filters_line(filters)], []]
        content = tabular.to_xlsx(
            {
                tr("Resumen", "Summary"): header + counts + [[]] + rates + [[]] + cancellations,
                tr("Médicos", "Doctors"): doctor_rows
                + [[]]
                + [[key, t(text)] for key, text in reporting.DOCTOR_FORMULAS.items()],
                tr("Puntualidad", "Punctuality"): punctuality_rows,
            }
        )
        return download(content, name=f"{stem}.xlsx")

    def table(title: str, rows: list[list[tabular.Cell]]) -> list[tuple[str, bool]]:
        printed = [(title, True)]
        printed += [
            (" | ".join("" if v is None else str(v) for v in row), i == 0)
            for i, row in enumerate(rows)
        ]
        return [*printed, ("", False)]

    lines = [
        (tr("Resumen de citas", "Appointment summary"), True),
        (_filters_line(filters), False),
        ("", False),
    ]
    lines += table(tr("Embudo", "Funnel"), counts) + table(tr("Indicadores", "Indicators"), rates)
    lines += table(tr("Cancelaciones por motivo", "Cancellations by reason"), cancellations)
    lines += table(tr("Médicos", "Doctors"), doctor_rows)
    lines += [(f"{key}: {t(text)}", False) for key, text in reporting.DOCTOR_FORMULAS.items()]
    lines += [("", False), *table(tr("Puntualidad", "Punctuality"), punctuality_rows)]
    return download(tabular.to_pdf(lines), name=f"{stem}.pdf")


@admin_router.get(
    "/reports/appointments/export",
    summary="Download the appointments behind one figure as Excel or CSV, masked",
    response_class=Response,
)
async def export_detail(
    session: SessionDep,
    scope: ClinicScopeDep,
    filters: Annotated[DetailExportIn, Query()],
) -> Response:
    """Every row behind a figure, masked as the screen is, with text cells neutralised."""
    set_export_locale(filters.locale)
    await _audit_report(
        session,
        clinic_id=scope.clinic_id,
        view=f"appointments.{filters.format}",
        filters=filters,
    )
    rows, _ = await reporting.detail(
        session, _to_filter(scope.clinic_id, filters), figure=filters.figure, limit=None
    )
    table: list[list[tabular.Cell]] = [
        _head(
            "Cita",
            "Fecha y hora",
            "Estado",
            "Médico",
            "Paciente",
            "Tipo doc.",
            "Documento",
            "Teléfono",
            "Correo",
            "Evento",
            "Cuándo",
            "Quién",
            "Canal",
            "Motivo",
            "Cancelada por",
        )
    ]
    for row in rows:
        out = _detail_out(row)
        table.append(
            [
                str(out.appointment_id),
                _local(out.starts_at),
                out.status,
                out.doctor_name,
                out.patient_name,
                out.document_type,
                out.document_number_masked,
                out.phone_masked,
                out.email_masked,
                t(_FIGURE_ES.get(out.event or "", out.event)),
                _local(out.occurred_at),
                out.actor,
                out.channel,
                out.reason,
                t(_SIDE_ES.get(out.cancelled_by or "", out.cancelled_by)),
            ]
        )
    stem = f"citas_{filters.figure}_{filters.start_date}_{filters.end_date}"
    if filters.format == "csv":
        return download(tabular.to_csv(table), name=f"{stem}.csv")
    sheet = t(_FIGURE_ES[filters.figure]) or _FIGURE_ES[filters.figure]
    return download(tabular.to_xlsx({sheet: table}), name=f"{stem}.xlsx")
