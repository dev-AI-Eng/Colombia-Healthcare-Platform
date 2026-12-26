"""The telemedicine session service (M9).

The exit criterion this milestone proves lives here: a confirmed telemedicine
appointment produces a valid, time-boxed join link on both the patient and the
doctor side. `enable` creates the session for a *confirmed* appointment only, of
a patient who authorizes telemedicine (checked again each time a link is opened),
mints a provider room, and issues two unguessable tokens; `join` resolves a
token, enforces the time box (the link works only between `valid_from` and
`valid_until`, and never once the session is completed), and returns the
provider URL for that side. Every call is audit-logged against the patient.

The join link itself is ours -- our tokenised endpoint -- so the time box is
enforced by our code regardless of which provider minted the room. The provider
(the client's spike pick) only supplies the destination URL.

Automated patient delivery of the link over WhatsApp is a client-side
dependency, not built here: a proactive message outside the 24-hour window must
be a Meta-approved template (a deploy dependency, CLAUDE.md 9a), and whether the
link may be sent by WhatsApp at all is a legal question for the client's counsel
(Resolucion 1644 de 2026, Art. 24.5). Until both are answered, staff read the
links from the API and send them through the clinic's existing channels.
"""

from __future__ import annotations

import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access
from src.identity.models import ConsentPurpose
from src.identity.repository import has_live_consent
from src.registry.repository import not_deleted
from src.scheduling.models import Appointment, AppointmentStatus
from src.telemedicine.models import TelemedicineSession, TelemedicineStatus
from src.telemedicine.provider import VideoProvider

#: The time box around the appointment: the link opens this long before the start
#: and closes this long after the end. ponytail: constants; move to clinic
#: settings if clinics need their own grace windows.
_LEAD = timedelta(minutes=15)
_GRACE = timedelta(minutes=30)


class TelemedicineError(Exception):
    """A telemedicine action refused on a rule. Carries Spanish for staff."""

    def __init__(self, detail_es: str) -> None:
        super().__init__(detail_es)
        self.detail_es = detail_es


class NotFound(TelemedicineError):
    def __init__(self) -> None:
        super().__init__("No existe esa sesión de telemedicina.")


class AppointmentNotFound(TelemedicineError):
    def __init__(self) -> None:
        super().__init__("No existe esa cita en esta clínica.")


class NotConfirmed(TelemedicineError):
    def __init__(self) -> None:
        super().__init__("Solo una cita confirmada puede tener sesión de telemedicina.")


class ConsentMissing(TelemedicineError):
    def __init__(self) -> None:
        super().__init__(
            "El paciente no tiene una autorización vigente para telemedicina. "
            "Regístrela en su ficha."
        )


class LinkExpired(TelemedicineError):
    def __init__(self) -> None:
        super().__init__("El enlace no está activo en este momento.")


@dataclass(frozen=True, slots=True)
class Joined:
    """The result of following a join link: which side, and where it goes."""

    session_id: uuid.UUID
    side: str
    url: str


def _token() -> str:
    return secrets.token_urlsafe(32)


async def _authorized(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> bool:
    return await has_live_consent(
        session,
        clinic_id=clinic_id,
        patient_id=patient_id,
        purpose=ConsentPurpose.TELEMEDICINE,
    )


async def enable(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    appointment_id: uuid.UUID,
    provider: VideoProvider,
    now: datetime,
) -> TelemedicineSession:
    """Create a telemedicine session for a confirmed appointment (idempotent per appointment)."""
    appointment = await session.scalar(
        select(Appointment).where(
            Appointment.id == appointment_id,
            Appointment.clinic_id == clinic_id,
            not_deleted(Appointment.patient_id),
        )
    )
    if appointment is None:
        raise AppointmentNotFound()
    if not await _authorized(session, clinic_id=clinic_id, patient_id=appointment.patient_id):
        raise ConsentMissing()

    existing = await session.scalar(
        select(TelemedicineSession).where(
            TelemedicineSession.appointment_id == appointment_id,
            TelemedicineSession.clinic_id == clinic_id,
        )
    )
    if existing is not None:
        return existing
    if appointment.status != AppointmentStatus.CONFIRMED:
        raise NotConfirmed()

    # The `during_bounded` CHECK on appointments guarantees both bounds are finite,
    # so the subtraction/addition below is always on real datetimes.
    start, end = appointment.during.lower, appointment.during.upper

    room = provider.create_room(reference=str(appointment_id))
    telemedicine = TelemedicineSession(
        clinic_id=clinic_id,
        appointment_id=appointment_id,
        patient_id=appointment.patient_id,
        status=TelemedicineStatus.SCHEDULED,
        provider=provider.name,
        provider_room=room.room_id,
        patient_url=room.patient_url,
        doctor_url=room.doctor_url,
        patient_token=_token(),
        doctor_token=_token(),
        valid_from=start - _LEAD,  # type: ignore[operator]
        valid_until=end + _GRACE,  # type: ignore[operator]
    )
    session.add(telemedicine)
    await session.flush()
    await record_access(
        session,
        AccessAction.CREATE,
        Access(
            resource="telemedicine_sessions",
            resource_id=str(telemedicine.id),
            patient_id=appointment.patient_id,
        ),
    )
    await session.flush()
    return telemedicine


async def _require(
    session: AsyncSession, *, clinic_id: uuid.UUID, session_id: uuid.UUID
) -> TelemedicineSession:
    telemedicine = await session.scalar(
        select(TelemedicineSession).where(
            TelemedicineSession.id == session_id,
            TelemedicineSession.clinic_id == clinic_id,
            not_deleted(TelemedicineSession.patient_id),
        )
    )
    if telemedicine is None:
        raise NotFound()
    return telemedicine


async def join(session: AsyncSession, *, clinic_id: uuid.UUID, token: str, now: datetime) -> Joined:
    """Follow a join link: enforce the time box, mark the side joined, return the URL."""
    telemedicine = await session.scalar(
        select(TelemedicineSession).where(
            TelemedicineSession.clinic_id == clinic_id,
            not_deleted(TelemedicineSession.patient_id),
            or_(
                TelemedicineSession.patient_token == token,
                TelemedicineSession.doctor_token == token,
            ),
        )
    )
    if telemedicine is None:
        raise NotFound()

    is_patient = telemedicine.patient_token == token
    if (
        telemedicine.status == TelemedicineStatus.COMPLETED
        or now < telemedicine.valid_from
        or now > telemedicine.valid_until
    ):
        raise LinkExpired()
    # Withdrawing the authorization closes the link for both sides. The answer is the same as
    # for an expired one: the link is public, and why it closed is the patient's affair.
    if not await _authorized(session, clinic_id=clinic_id, patient_id=telemedicine.patient_id):
        raise LinkExpired()

    if is_patient:
        telemedicine.patient_joined_at = now
        url = telemedicine.patient_url
    else:
        telemedicine.doctor_joined_at = now
        url = telemedicine.doctor_url
    if telemedicine.status == TelemedicineStatus.SCHEDULED:
        telemedicine.status = TelemedicineStatus.JOINED

    # Following the link discloses the consultation's video URL, attributed to the patient.
    await record_access(
        session,
        AccessAction.DISCLOSE,
        Access(
            resource="telemedicine_sessions",
            resource_id=str(telemedicine.id),
            patient_id=telemedicine.patient_id,
            fields_disclosed=("video_url",),
        ),
    )
    await session.flush()
    return Joined(session_id=telemedicine.id, side="patient" if is_patient else "doctor", url=url)


async def complete(
    session: AsyncSession, *, clinic_id: uuid.UUID, session_id: uuid.UUID
) -> TelemedicineSession:
    """Close a session. The link stops working once the status is completed."""
    telemedicine = await _require(session, clinic_id=clinic_id, session_id=session_id)
    telemedicine.status = TelemedicineStatus.COMPLETED
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(
            resource="telemedicine_sessions",
            resource_id=str(telemedicine.id),
            patient_id=telemedicine.patient_id,
        ),
    )
    await session.flush()
    return telemedicine


def join_link(base_url: str, clinic_id: uuid.UUID, token: str) -> str:
    """The tokenised, time-boxed join link staff send through the clinic's channels."""
    return f"{base_url.rstrip('/')}/telemedicine/join/{clinic_id}/{token}"
