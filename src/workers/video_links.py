"""E-mail each video consultation's links, once, to the patient and to the doctor (M9).

E-mail is the channel that needs nobody else's approval. WhatsApp is not used: the message
would need a template Meta approves, and whether a join link may travel there at all is a
question for the client's counsel (Resolución 1644 de 2026, Art. 24.5).

A link goes out while its session is open, its appointment stands and its window has not
closed. The patient's needs a live telemedicine consent and one that covers e-mail (ADR-19).
What cannot be sent -- no address, no consent, no SMTP -- stays unsent, and the screen says so:
staff copy the link and hand it over. Moving the appointment clears the mark, so the new date
goes out with the same link. The placeholder rooms of a developer's machine are never sent.

The text is a template through the same gate as every other message (rule 1): the link is a
verified fact, and any other link in the draft is refused.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction, ActorKind, AuditContext, audit_context
from src.audit.service import Access, record_access
from src.channels import dispatch
from src.channels.provider import TextSender
from src.conversation import appointment_facts
from src.conversation import templates as T
from src.conversation.validator import MessageKind
from src.core.db import get_sessionmaker
from src.core.logging import get_logger
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.identity.models import ConsentChannel, ConsentPurpose
from src.registry.models import Doctor, Patient
from src.scheduling.models import Appointment, AppointmentStatus
from src.telemedicine.models import TelemedicineSession, TelemedicineStatus
from src.telemedicine.provider import FAKE
from src.telemedicine.service import join_link
from src.workers.no_response import allows, approved_text, live_consents

log = get_logger(__name__)

_STANDING = (AppointmentStatus.SCHEDULED, AppointmentStatus.CONFIRMED, AppointmentStatus.CHECKED_IN)


@dataclass(frozen=True)
class Outcome:
    sent: int = 0
    failed: int = 0


async def _patient_may_be_mailed(session: AsyncSession, video: TelemedicineSession) -> bool:
    consents = await live_consents(session, clinic_id=video.clinic_id, patient_id=video.patient_id)
    return any(purpose is ConsentPurpose.TELEMEDICINE for purpose, _ in consents) and any(
        allows(consents, purpose, ConsentChannel.EMAIL)
        for purpose in (ConsentPurpose.TELEMEDICINE, ConsentPurpose.APPOINTMENT_MESSAGING)
    )


async def send_due(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    now: dt.datetime,
    sender: TextSender,
    base_url: str,
) -> Outcome:
    """Send every link still to be sent in this clinic. Commits nothing."""
    waiting = (
        await session.execute(
            select(TelemedicineSession, Appointment, Patient, Doctor)
            .join(Appointment, Appointment.id == TelemedicineSession.appointment_id)
            .join(Patient, Patient.id == TelemedicineSession.patient_id)
            .join(Doctor, Doctor.id == Appointment.doctor_id)
            .where(
                TelemedicineSession.clinic_id == clinic_id,
                Patient.deleted_at.is_(None),
                TelemedicineSession.status != TelemedicineStatus.COMPLETED,
                TelemedicineSession.provider != FAKE,
                TelemedicineSession.valid_until > now,
                Appointment.status.in_(_STANDING),
                or_(
                    TelemedicineSession.patient_link_sent_at.is_(None),
                    TelemedicineSession.doctor_link_sent_at.is_(None),
                ),
            )
            .order_by(TelemedicineSession.valid_from)
            .with_for_update(of=TelemedicineSession, skip_locked=True)
        )
    ).all()

    sent = failed = 0
    for video, appointment, patient, doctor in waiting:
        builder, _ = await appointment_facts.clinic_facts(session, clinic_id=clinic_id)
        builder.set(
            appointment_starts_at=appointment.during.lower,
            patient_given_name=patient.given_names.split()[0] if patient.given_names else None,
        )
        sides = []
        if (
            video.patient_link_sent_at is None
            and patient.email
            and await _patient_may_be_mailed(session, video)
        ):
            sides.append(("patient", patient.email, video.patient_token, T.EMAIL_VIDEO_PATIENT))
        if video.doctor_link_sent_at is None and doctor.email:
            sides.append(("doctor", doctor.email, video.doctor_token, T.EMAIL_VIDEO_DOCTOR))

        for side, address, token, template in sides:
            facts = builder.set(video_link=join_link(base_url, clinic_id, token)).build()
            text = approved_text(template, facts, MessageKind.VIDEO_LINK)
            if text is None:
                log.warning("video_link.not_approved", session_id=str(video.id), side=side)
                continue
            try:
                await dispatch.deliver(
                    sender.send_text,
                    to=address,
                    text=text,
                    subject=T.render(T.EMAIL_VIDEO_SUBJECT, facts),
                )
            except Exception:
                log.exception("video_link.send_failed", session_id=str(video.id), side=side)
                failed += 1
                continue
            if side == "patient":
                video.patient_link_sent_at = now
            else:
                video.doctor_link_sent_at = now
            sent += 1
            # The address and the link were handed to the mail provider (rule 8).
            await record_access(
                session,
                AccessAction.DISCLOSE,
                Access(
                    resource="telemedicine_sessions",
                    resource_id=str(video.id),
                    patient_id=video.patient_id,
                    fields_disclosed=(f"{side}_link", f"{side}_email"),
                ),
            )
    await session.flush()
    return Outcome(sent=sent, failed=failed)


async def sweep_clinic(
    *, clinic_id: uuid.UUID, now: dt.datetime, sender: TextSender, base_url: str
) -> Outcome:
    """One clinic's links: scoped, audited as the system, one transaction."""
    context = AuditContext(
        actor_kind=ActorKind.SYSTEM, actor_id="video_link_sender", purpose="telemedicine"
    )
    with audit_context(context):
        async with get_sessionmaker()() as session:
            await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
            outcome = await send_due(
                session, clinic_id=clinic_id, now=now, sender=sender, base_url=base_url
            )
            await session.commit()
    return outcome
