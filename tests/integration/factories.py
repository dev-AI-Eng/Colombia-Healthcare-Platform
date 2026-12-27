"""Minimal record builders for integration tests."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from fastapi.testclient import TestClient
from sqlalchemy.dialects.postgresql import Range
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts.models import User, UserRole, UserSession
from src.api.dependencies import SESSION_COOKIE
from src.core.crypto import blind_index
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.identity.models import (
    BindingRelationship,
    Consent,
    ConsentChannel,
    ConsentPurpose,
    EvidenceKind,
    PhoneBinding,
)
from src.registry.models import Clinic, Doctor, DocumentType, Location, Patient
from src.scheduling.availability import colombian_holidays
from src.scheduling.models import (
    Appointment,
    AppointmentStatus,
    AppointmentType,
    AvailabilityRule,
)

PHONE = "+573001112233"
DOCUMENT = "1020304050"
#: What closing a pending case asks for.
RESOLVED = {"note": "Se llamó al paciente."}


@dataclass(frozen=True, slots=True)
class Graph:
    clinic_id: uuid.UUID
    doctor_id: uuid.UUID
    location_id: uuid.UUID
    appointment_type_id: uuid.UUID
    patient_id: uuid.UUID
    admin: Account
    staff: Account


@dataclass(frozen=True, slots=True)
class Account:
    """A member of staff who is signed in, and the cookie that proves it."""

    id: uuid.UUID
    clinic_id: uuid.UUID
    token: str


async def sign_in_account(
    session: AsyncSession,
    clinic_id: uuid.UUID,
    *,
    role: UserRole = UserRole.CLINIC_ADMIN,
    full_name: str = "Laura Admin",
    doctor_id: uuid.UUID | None = None,
) -> Account:
    """An account with a complete session, without going through the sign-in.

    The sign-in itself is tested in test_accounts.py; hashing a password for every test
    would add half a second to each. Flushed, not committed, under the bound clinic scope.
    """
    user = User(
        clinic_id=clinic_id,
        email=(email := f"{uuid.uuid4().hex}@clinica.example"),
        email_bidx=blind_index(email),
        full_name=full_name,
        role=role,
        doctor_id=doctor_id,
        password_hash="not a hash",
        totp_confirmed_at=datetime.now(UTC) - timedelta(days=30),
    )
    session.add(user)
    await session.flush()
    token = secrets.token_urlsafe(32)
    now = datetime.now(UTC)
    session.add(
        UserSession(
            clinic_id=clinic_id,
            user_id=user.id,
            token_hash=hashlib.sha256(token.encode()).digest(),
            last_seen_at=now,
            expires_at=now + timedelta(hours=1),
            second_factor_at=now,
        )
    )
    await session.flush()
    return Account(id=user.id, clinic_id=clinic_id, token=token)


async def create_graph(
    session: AsyncSession,
    *,
    name: str = "Clínica Prueba",
    hours: bool = False,
    consent: bool = False,
) -> Graph:
    """A clinic with one location, doctor, appointment type and patient, and two members of
    staff who are signed in: an administrator and a receptionist.

    Flushed, not committed. The clinic scope is left bound to the session's
    transaction, because row-level security rejects every child insert without
    it.

    `hours=True` also gives the doctor 06:00-22:00 every day. Since QA finding
    3, `booking.book` refuses a time the doctor does not work, so a test that
    books needs a schedule -- but it is opt-in rather than the default,
    because a test that *asserts on* the schedule (the availability, offers and
    doctor-detail suites) must start from a doctor with none, and a factory
    that always added rules made nine of those fail.

    Not 00:00-24:00: a `Window` must be ordered, and a 24-hour day would hide
    an off-by-one at midnight.

    `consent=True` also records the patient's live consent to appointment
    messages. Opt-in for the same reason as `hours`: a reminder is due only to
    a patient who consented, while the suites that test the absence of consent
    must start without one.
    """
    clinic = Clinic(name=name)
    session.add(clinic)
    await session.flush()
    await apply_clinic_scope(session, ClinicScope(clinic_id=clinic.id))
    location = Location(clinic_id=clinic.id, name="Sede", address="Calle 1 # 2-3")
    doctor = Doctor(
        clinic_id=clinic.id, full_name="Sara Betancur de la Cruz", specialty="Medicina General"
    )
    appointment_type = AppointmentType(clinic_id=clinic.id, name="Consulta", duration_minutes=20)
    patient = Patient(
        clinic_id=clinic.id,
        document_type=DocumentType.CC,
        document_number=DOCUMENT,
        document_number_bidx=blind_index(DOCUMENT),
        given_names="Ana",
        family_names="Gómez Ruiz",
        phone_e164=PHONE,
        phone_e164_bidx=blind_index(PHONE),
        email="ana.gomez@example.com",
    )
    session.add_all([location, doctor, appointment_type, patient])
    await session.flush()
    if hours:
        session.add_all(
            [
                AvailabilityRule(
                    clinic_id=clinic.id,
                    doctor_id=doctor.id,
                    location_id=location.id,
                    weekday=weekday,
                    start_time=time(6, 0),
                    end_time=time(22, 0),
                    valid_from=date(2020, 1, 1),
                )
                for weekday in range(7)
            ]
        )
        await session.flush()
    if consent:
        session.add(
            Consent(
                clinic_id=clinic.id,
                patient_id=patient.id,
                purpose=ConsentPurpose.APPOINTMENT_MESSAGING,
                channel=ConsentChannel.WHATSAPP,
                granted_at=datetime(2020, 1, 1, tzinfo=BOGOTA),
                evidence_kind=EvidenceKind.IMPORTED_DECLARATION,
                policy_version="test-v1",
            )
        )
        await session.flush()
    return Graph(
        clinic_id=clinic.id,
        doctor_id=doctor.id,
        location_id=location.id,
        appointment_type_id=appointment_type.id,
        patient_id=patient.id,
        admin=await sign_in_account(session, clinic.id),
        staff=await sign_in_account(
            session, clinic.id, role=UserRole.STAFF, full_name="Mateo Recepción"
        ),
    )


def appointment(
    graph: Graph,
    start: datetime,
    *,
    minutes: int = 20,
    status: AppointmentStatus = AppointmentStatus.SCHEDULED,
    expires_at: datetime | None = None,
    patient_id: uuid.UUID | None = None,
) -> Appointment:
    return Appointment(
        clinic_id=graph.clinic_id,
        patient_id=patient_id or graph.patient_id,
        doctor_id=graph.doctor_id,
        location_id=graph.location_id,
        appointment_type_id=graph.appointment_type_id,
        during=Range(start, start + timedelta(minutes=minutes), bounds="[)"),
        status=status,
        expires_at=expires_at,
    )


def sign_in(client: TestClient, account: Account) -> TestClient:
    """Send this account's cookie, and nothing else, on every subsequent request."""
    client.params = {}
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, account.token)
    return client


def scope_client(client: TestClient, graph: Graph) -> TestClient:
    """Sign in as the clinic's administrator.

    `clinic_id` is sent as well, as every caller written before accounts existed sends it.
    It decides nothing: `sign_in` alone is enough, and another clinic's is a 404.
    """
    sign_in(client, graph.admin)
    client.params = {"clinic_id": str(graph.clinic_id)}
    return client


def _without_holidays(month: datetime) -> datetime:
    """`month`, or the first month after it with no holiday on days 1-28."""
    while any(d.month == month.month and d.day <= 28 for d in colombian_holidays(month.year)):
        month = (month + timedelta(days=32)).replace(day=1)
    return month


#: The month every `at()` date falls in: at least a month ahead, with no holidays.
#:
#: These dates used to be hard-coded to October 2026, which was in the future
#: when they were written and is in the past now. That was harmless until
#: `booking.check_eligible` began refusing a start before `now` -- then twenty
#: tests across the API and sweeper suites began failing on a correct refusal,
#: because they book through HTTP where the clock is the real one. Anchoring to
#: a future month fixes them all and stops the clock doing it again.
#:
#: A whole month ahead, not a few days, so that `at(28, ...)` is still in the
#: future and a test running at 23:50 on the last day of a month does not see
#: its own dates slide into the past mid-run.
#:
#: And a month with no Colombian public holiday on days 1-28. `create_graph`
#: opens the doctor every day, but `open_windows` closes a holiday, so a fixed
#: day number booked whatever the anchor month put under it: when the anchor
#: rolled into December, `at(8, ...)` became 8 December, Inmaculada Concepción,
#: and a test about clinic ownership failed on "no hours". In practice this
#: picks the next February or September.
_ANCHOR: Final = _without_holidays(
    (datetime.now(tz=BOGOTA).replace(day=1) + timedelta(days=40)).replace(day=1)
)


def at(day: int, hour: int, minute: int = 0) -> datetime:
    """A Bogotá-local time on `day` of the anchor month, which is always future.

    The day-of-month is kept as the caller gives it, because several tests
    depend on two `at()` values being the same or different days, and on a
    specific weekday only via `date.weekday()` rather than a literal.
    """
    return _ANCHOR.replace(day=day, hour=hour, minute=minute, second=0, microsecond=0)


async def commit(session: AsyncSession, graph: Graph) -> None:
    """Commit and bind the clinic again: the scope ends with the transaction that held it."""
    await session.commit()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))


async def grant(session: AsyncSession, graph: Graph, purpose: ConsentPurpose) -> Consent:
    """The graph's patient authorizes one purpose, in writing."""
    consent = Consent(
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        purpose=purpose,
        channel=ConsentChannel.ANY,
        granted_at=at(1, 8),
        evidence_kind=EvidenceKind.WRITTEN,
        policy_version="test-v1",
    )
    session.add(consent)
    await session.flush()
    return consent


async def add_patient_records(session: AsyncSession, graph: Graph) -> uuid.UUID:
    """Add a consent, a self binding, one appointment, and a second patient sharing
    the first patient's phone. Returns the appointment id. Commits."""
    booking = appointment(graph, at(5, 9))
    session.add(booking)
    session.add(
        Consent(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            purpose=ConsentPurpose.APPOINTMENT_MESSAGING,
            channel=ConsentChannel.WHATSAPP,
            granted_at=at(1, 8),
            evidence_kind=EvidenceKind.IMPORTED_DECLARATION,
            policy_version="test-v1",
        )
    )
    sibling = Patient(
        clinic_id=graph.clinic_id,
        document_type=DocumentType.TI,
        document_number="1122334455",
        document_number_bidx=blind_index("1122334455"),
        given_names="Tomás",
        family_names="Gómez Ruiz",
    )
    session.add(sibling)
    await session.flush()
    session.add_all(
        [
            PhoneBinding(
                clinic_id=graph.clinic_id,
                phone_e164_bidx=blind_index(PHONE),
                patient_id=graph.patient_id,
                relationship_kind=BindingRelationship.SELF,
            ),
            PhoneBinding(
                clinic_id=graph.clinic_id,
                phone_e164_bidx=blind_index(PHONE),
                patient_id=sibling.id,
                relationship_kind=BindingRelationship.GUARDIAN,
            ),
        ]
    )
    await commit(session, graph)
    return booking.id
