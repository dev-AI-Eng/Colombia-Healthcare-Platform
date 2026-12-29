"""What the clinic's administrator sets, and how far the clinic's setup has got.

Only what the clinic decides for itself is here. The Meta number behind its WhatsApp is
connected by whoever runs the server (`python -m src.accounts.manage connect-whatsapp`).
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from datetime import time as dt_time
from typing import Annotated, Any, Final

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts import service as accounts
from src.accounts.models import User
from src.api.dependencies import AdminDep, SessionDep, require_admin
from src.api.review.patient_auth import canonical_phone
from src.audit.context import AccessAction
from src.audit.service import Access, record_access
from src.channels.cloud import NUMBER_SETTING
from src.conversation.appointment_facts import (
    ARRIVE_MINUTES_SETTING,
    CLINIC_PHONE_SETTING,
    DEFAULT_ARRIVE_MINUTES,
)
from src.core.timezones import BOGOTA
from src.exports.service import SECOND_APPROVER_SETTING
from src.identity.models import Consent, ConsentPurpose
from src.onboarding import repository as onboarding
from src.registry import repository as registry
from src.registry.models import Clinic, Doctor, Location, Patient
from src.scheduling.models import (
    ACTIVE_STATUSES,
    Appointment,
    AppointmentType,
    AvailabilityException,
    AvailabilityRule,
    ExceptionKind,
)
from src.workers.no_response import SMS_SETTING

router = APIRouter(dependencies=[Depends(require_admin)])

SECOND_APPROVER_NEEDS_TWO: Final = (
    "Para exigir una segunda aprobación la clínica necesita al menos dos administradores activos."
)

#: One administrator could otherwise take the second one away, export, and put it back.
SECOND_APPROVER_STAYS: Final = (
    "La segunda aprobación no se puede quitar desde aquí. Pídaselo a quien administra la "
    "plataforma."
)


class LocationIn(BaseModel):
    id: uuid.UUID
    address: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]


class LocationSetting(BaseModel):
    id: uuid.UUID
    name: str
    address: str


class SettingsIn(BaseModel):
    phone: Annotated[str, Field(max_length=40)]
    locations: list[LocationIn]
    arrive_minutes_early: Annotated[int, Field(ge=0, le=180)]
    sms_enabled: bool
    export_second_approver: bool


class SettingsOut(BaseModel):
    #: In E.164. Every message to a patient gives it, so nothing is sent while it is null.
    phone: str | None
    locations: list[LocationSetting]
    arrive_minutes_early: int
    sms_enabled: bool
    export_second_approver: bool
    #: Administrators who can sign in: a second approver needs two.
    active_admins: int

    @classmethod
    def build(cls, clinic: Clinic, locations: Sequence[Location], *, admins: int) -> SettingsOut:
        config = clinic.settings or {}
        return cls(
            phone=config.get(CLINIC_PHONE_SETTING),
            locations=[
                LocationSetting(id=place.id, name=place.name, address=place.address)
                for place in locations
            ],
            arrive_minutes_early=config.get(ARRIVE_MINUTES_SETTING, DEFAULT_ARRIVE_MINUTES),
            # The same tests the senders and the exports make: only a true value counts.
            sms_enabled=config.get(SMS_SETTING) is True,
            export_second_approver=config.get(SECOND_APPROVER_SETTING) is True,
            active_admins=admins,
        )


async def _clinic(session: AsyncSession, clinic_id: uuid.UUID, *, lock: bool = False) -> Clinic:
    # An account belongs to a clinic, so the row is there. `key_share`, or the lock would stop
    # everything the clinic writes: every row of it names the clinic (see accounts/service.py).
    clinic: Clinic = await session.get_one(
        Clinic, clinic_id, with_for_update={"key_share": True} if lock else None
    )
    return clinic


@router.get("/settings", response_model=SettingsOut, summary="What the clinic has set")
async def read_settings(session: SessionDep, admin: AdminDep) -> SettingsOut:
    return SettingsOut.build(
        await _clinic(session, admin.clinic_id),
        await registry.list_locations(session, clinic_id=admin.clinic_id),
        admins=await accounts.active_admins(session, clinic_id=admin.clinic_id),
    )


@router.put("/settings", response_model=SettingsOut, summary="Change what the clinic has set")
async def change_settings(session: SessionDep, admin: AdminDep, body: SettingsIn) -> SettingsOut:
    """The clinic's row is locked while it changes, so two administrators saving at once do not
    undo each other, and what is not on this screen is kept as it is."""
    clinic = await _clinic(session, admin.clinic_id, lock=True)
    admins = await accounts.active_admins(session, clinic_id=admin.clinic_id)
    places = await registry.list_locations(session, clinic_id=admin.clinic_id)
    addresses = {place.id: place.address for place in body.locations}
    if unknown := addresses.keys() - {place.id for place in places}:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{len(unknown)} location(s) not found")

    before = SettingsOut.build(clinic, places, admins=admins)
    if body.export_second_approver and not before.export_second_approver and admins < 2:
        raise HTTPException(status.HTTP_409_CONFLICT, SECOND_APPROVER_NEEDS_TWO)
    if before.export_second_approver and not body.export_second_approver:
        raise HTTPException(status.HTTP_409_CONFLICT, SECOND_APPROVER_STAYS)
    clinic.settings = {
        **(clinic.settings or {}),
        CLINIC_PHONE_SETTING: canonical_phone(body.phone),
        ARRIVE_MINUTES_SETTING: body.arrive_minutes_early,
        SMS_SETTING: body.sms_enabled,
        SECOND_APPROVER_SETTING: body.export_second_approver,
    }
    for place in places:
        place.address = addresses.get(place.id, place.address)
    after = SettingsOut.build(clinic, places, admins=admins)

    old, new = before.model_dump(), after.model_dump()
    if changed := ", ".join(field for field in new if new[field] != old[field]):
        await record_access(
            session,
            AccessAction.UPDATE,
            Access(
                resource="clinic_settings",
                resource_id=str(clinic.id),
                detail={"changed": changed},
            ),
        )
    return after


class SetupStep(BaseModel):
    key: str
    done: bool
    #: How many there are, or how many are missing where the sentence says so.
    count: int
    detail_es: str


class ImportOut(BaseModel):
    id: uuid.UUID
    filename: str
    status: str
    started_at: datetime
    started_by_name: str | None
    rows_total: int | None
    rows_valid: int | None
    rows_review: int | None
    rows_invalid: int | None


class SetupOut(BaseModel):
    steps: list[SetupStep]
    imports: list[ImportOut]


def _so_many(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


async def _steps(session: AsyncSession, clinic: Clinic, *, admin_id: uuid.UUID) -> list[SetupStep]:
    async def count(statement: Any) -> int:
        counted = await session.scalar(select(func.count()).select_from(statement.subquery()))
        return counted or 0

    here = clinic.id
    now = datetime.now(UTC)
    config = clinic.settings or {}
    phone = config.get(CLINIC_PHONE_SETTING)
    whatsapp = bool(config.get(NUMBER_SETTING))
    places = await registry.list_locations(session, clinic_id=here)
    unaddressed = [place.name for place in places if not (place.address or "").strip()]
    doctors = select(Doctor.id).where(Doctor.clinic_id == here, Doctor.active)
    with_hours = select(AvailabilityRule.doctor_id).where(
        AvailabilityRule.clinic_id == here,
        func.coalesce(AvailabilityRule.valid_until, now.date()) >= now.date(),
    )
    doctors_count = await count(doctors)
    idle = await count(doctors.where(Doctor.id.not_in(with_hours)))
    types = await count(select(AppointmentType.id).where(AppointmentType.clinic_id == here))
    patients = await count(
        select(Patient.id).where(Patient.clinic_id == here, Patient.deleted_at.is_(None))
    )
    expected = (
        select(Appointment.patient_id)
        .join(Patient, Patient.id == Appointment.patient_id)
        .where(
            Appointment.clinic_id == here,
            Appointment.status.in_(ACTIVE_STATUSES),
            func.lower(Appointment.during) > now,
            Patient.deleted_at.is_(None),
        )
    )
    appointments = await count(expected)
    agreed = select(Consent.patient_id).where(
        Consent.clinic_id == here,
        Consent.purpose == ConsentPurpose.APPOINTMENT_MESSAGING,
        Consent.revoked_at.is_(None),
    )
    silent = await count(expected.where(Appointment.patient_id.not_in(agreed)).distinct())
    team = await count(
        select(User.id).where(
            User.clinic_id == here,
            User.id != admin_id,
            User.disabled_at.is_(None),
            User.password_hash.is_not(None),
        )
    )

    def step(key: str, done: bool, number: int, detail: str) -> SetupStep:
        return SetupStep(key=key, done=done, count=number, detail_es=detail)

    return [
        step(
            "phone",
            bool(phone),
            int(bool(phone)),
            "Los mensajes dan el teléfono de la clínica."
            if phone
            else "Falta el teléfono de la clínica: sin él no sale ningún mensaje.",
        ),
        step(
            "addresses",
            bool(places) and not unaddressed,
            len(places) - len(unaddressed),
            f"Falta la dirección de: {', '.join(unaddressed)}."
            if unaddressed
            else f"{_so_many(len(places), 'sede', 'sedes')} con dirección.",
        ),
        step(
            "whatsapp",
            whatsapp,
            int(whatsapp),
            "El número de WhatsApp está conectado."
            if whatsapp
            else "El número de WhatsApp no está conectado. Lo conecta quien administra el sistema.",
        ),
        step(
            "doctors",
            doctors_count > 0,
            doctors_count,
            f"{_so_many(doctors_count, 'profesional activo', 'profesionales activos')}.",
        ),
        step(
            "hours",
            doctors_count > 0 and idle == 0,
            idle,
            f"{_so_many(idle, 'profesional', 'profesionales')} sin horario: no se les puede "
            "agendar."
            if idle
            else "Todos los profesionales tienen horario."
            if doctors_count
            else "Primero hay que cargar los profesionales.",
        ),
        step(
            "appointment_types",
            types > 0,
            types,
            f"{_so_many(types, 'tipo de cita', 'tipos de cita')}.",
        ),
        step("patients", patients > 0, patients, f"{_so_many(patients, 'paciente', 'pacientes')}."),
        step(
            "appointments",
            appointments > 0,
            appointments,
            f"{_so_many(appointments, 'cita próxima', 'citas próximas')}.",
        ),
        step(
            "authorizations",
            appointments > 0 and silent == 0,
            silent,
            f"{_so_many(silent, 'paciente', 'pacientes')} con cita próxima sin autorización "
            "vigente: no recibirán mensajes."
            if silent
            else "Todos los pacientes con cita próxima autorizaron los mensajes."
            if appointments
            else "Todavía no hay citas próximas.",
        ),
        step(
            "team",
            team > 0,
            team,
            f"{_so_many(team, 'cuenta activa', 'cuentas activas')} además de la suya.",
        ),
    ]


@router.get("/onboarding-status", response_model=SetupOut, summary="What the clinic still lacks")
async def setup_status(session: SessionDep, admin: AdminDep) -> SetupOut:
    """Each step of getting a clinic going, counted from its own data, and its latest imports."""
    clinic = await _clinic(session, admin.clinic_id)
    names = await accounts.names(session, clinic_id=admin.clinic_id)
    imports = await onboarding.list_sessions(session, clinic_id=admin.clinic_id, limit=10)
    return SetupOut(
        steps=await _steps(session, clinic, admin_id=admin.id),
        imports=[
            ImportOut(
                id=run.id,
                filename=run.filename,
                status=run.status,
                started_at=run.started_at,
                started_by_name=names.get(run.actor_id or ""),
                rows_total=run.total_rows,
                rows_valid=run.valid_rows,
                rows_review=run.review_rows,
                rows_invalid=run.invalid_rows,
            )
            for run in imports
        ],
    )


class ExceptionIn(BaseModel):
    """A dated change to a doctor's weekly hours: a day off, or hours added on one date."""

    on_date: date
    kind: ExceptionKind
    #: Both or neither. Neither, on a day off, is the whole day.
    start_time: dt_time | None = None
    end_time: dt_time | None = None


class ExceptionCreatedOut(BaseModel):
    id: uuid.UUID
    #: Appointments of that doctor on that date that a day off now leaves outside the hours;
    #: they appear in the doctor's month as what no longer fits, for staff to move.
    appointments_on_that_day: int


EXCEPTION_TIMES: Final = (
    "Indique la hora de inicio y la de fin, y que el fin sea después del inicio. Para un día "
    "libre completo, deje las dos horas vacías."
)


@router.post(
    "/doctors/{doctor_id}/exceptions",
    response_model=ExceptionCreatedOut,
    status_code=status.HTTP_201_CREATED,
    summary="Add a day off or extra hours to a doctor's schedule",
)
async def add_exception(
    session: SessionDep, admin: AdminDep, doctor_id: uuid.UUID, body: ExceptionIn
) -> ExceptionCreatedOut:
    """The client's point 20: an "Add exception" button on the doctor's page.

    The slot search reads exceptions every time, so a day off takes effect at once. It never
    moves an appointment already booked: those are counted back, and the doctor's month shows
    them as what no longer fits, for a person to move.
    """
    doctor = await session.scalar(
        select(Doctor).where(Doctor.clinic_id == admin.clinic_id, Doctor.id == doctor_id)
    )
    if doctor is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ese médico no existe en esta clínica.")
    paired = (body.start_time is None) == (body.end_time is None)
    ordered = body.start_time is None or (
        body.end_time is not None and body.end_time > body.start_time
    )
    needs_times = body.kind is ExceptionKind.EXTRA_HOURS and body.start_time is None
    if not paired or not ordered or needs_times:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, EXCEPTION_TIMES)

    exception = AvailabilityException(
        clinic_id=admin.clinic_id,
        doctor_id=doctor_id,
        on_date=body.on_date,
        kind=body.kind,
        start_time=body.start_time,
        end_time=body.end_time,
    )
    session.add(exception)
    await session.flush()
    day_start = datetime.combine(body.on_date, dt_time(0), tzinfo=BOGOTA)
    on_that_day = await session.scalar(
        select(func.count())
        .select_from(Appointment)
        .where(
            Appointment.clinic_id == admin.clinic_id,
            Appointment.doctor_id == doctor_id,
            Appointment.status.in_(ACTIVE_STATUSES),
            func.lower(Appointment.during) >= day_start,
            func.lower(Appointment.during) < day_start + timedelta(days=1),
        )
    )
    await record_access(
        session,
        AccessAction.CREATE,
        Access(
            resource="availability_exceptions",
            resource_id=str(exception.id),
            detail={"doctor_id": str(doctor_id), "kind": body.kind.value},
        ),
    )
    return ExceptionCreatedOut(
        id=exception.id,
        appointments_on_that_day=(on_that_day or 0)
        if body.kind is ExceptionKind.UNAVAILABLE
        else 0,
    )
