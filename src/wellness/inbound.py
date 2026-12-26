"""Intercept a patient's reply to a wellness check-in, before the graph sees it.

This is what keeps the wellness flow out of the generator/evaluator (ADR-06, M7): every
reply goes to human staff, and the system sends at most the fixed acknowledgment. The
webhook calls `intercept` for every inbound message. A handled one is in the staff queue and
the graph is never run for it; None means the message takes the normal path.

Which messages are replies, where the patient also has appointments:

* For `REPLY_WINDOW` after the check-in, and after each reply, everything is -- "si" and "no"
  too -- unless an appointment message went out after the check-in and the text answers it.
* Then, until `LATE_WINDOW` after the check-in, everything that does not name an appointment
  is, unless an appointment message went out since: then it is that message's answer.

In doubt the message goes to staff. A reply the graph received would be answered "no logramos
entender" and nobody would read it.

The replies of one check-in share one open case, acknowledged once, when it is raised. A
patient who asks for no more messages is not acknowledged: their authorizations are withdrawn
and the case says so.

`offers.escalate` is not imported here on purpose: `wellness` may import another
context's models and repository, not its service, so the escalation is created
and audited inline, exactly as `reminders` does for its own cases. What the text says about
appointments is `Reading`, which the webhook fills from the conversation's classifier.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access
from src.identity import repository as identity
from src.identity.models import ConsentChannel, ConsentPurpose, PhoneBinding
from src.registry.models import Clinic
from src.scheduling.models import (
    ACTIVE_STATUSES,
    Appointment,
    AppointmentStatus,
    Escalation,
    EscalationReason,
    EscalationStatus,
)
from src.wellness import service, templates
from src.wellness.models import WellnessCheckin, WellnessStatus

#: After the check-in, or the patient's last reply to it, everything they write is a reply.
REPLY_WINDOW = dt.timedelta(hours=24)
#: How long after a check-in a late reply still reaches staff.
LATE_WINDOW = dt.timedelta(days=7)

#: What staff read when there are no words: a voice note nobody could transcribe, a picture.
UNREADABLE = "(Envió un audio, una imagen u otro archivo que el sistema no puede leer.)"

_DETAIL = (
    "El paciente respondió a un chequeo de bienestar. "
    "Lea su mensaje y contáctelo; el sistema solo envió un acuse."
)
_DETAIL_OPT_OUT = (
    "El paciente respondió a un chequeo de bienestar y pidió no recibir más mensajes. "
    "Sus autorizaciones de mensajes quedaron retiradas y no se le envió ningún acuse."
)


@dataclass(frozen=True)
class Reading:
    """What the conversation's classifier found in the text."""

    #: It could answer an appointment message: a clear number, "si", "no", "otra fecha".
    answers_appointment: bool
    #: It is about an appointment whatever was sent before: a clear number, "mi cita".
    names_appointment: bool
    opts_out: bool


@dataclass(frozen=True)
class WellnessReply:
    """A handled wellness reply: the case it is in, and what to acknowledge with, if anything."""

    patient_id: uuid.UUID
    checkin_id: uuid.UUID
    escalation_id: uuid.UUID
    acknowledge: bool
    ack_template: str
    ack_params: tuple[str, ...]


async def _appointment_message_since(session: AsyncSession, checkin: WellnessCheckin) -> bool:
    """Whether the clinic wrote to this patient about an appointment after the check-in."""
    last = func.greatest(
        Appointment.first_message_sent_at,
        Appointment.reminded_at,
        Appointment.menu_sent_at,
        Appointment.cancel_asked_at,
        # A list of dates is a set of holds.
        case((Appointment.status == AppointmentStatus.HOLD, Appointment.created_at)),
    )
    found = await session.scalar(
        select(Appointment.id)
        .where(
            Appointment.clinic_id == checkin.clinic_id,
            Appointment.patient_id == checkin.patient_id,
            Appointment.status.in_(ACTIVE_STATUSES),
            last > checkin.sent_at,
        )
        .limit(1)
    )
    return found is not None


async def intercept(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    sender_bidx: bytes,
    text: str,
    reading: Reading,
    now: dt.datetime,
) -> WellnessReply | None:
    """Return a handled wellness reply, or None to let the normal path run.

    The caller has already claimed the inbound message and scoped the clinic.
    """
    checkin_id = await session.scalar(
        select(WellnessCheckin.id)
        .join(PhoneBinding, PhoneBinding.patient_id == WellnessCheckin.patient_id)
        .where(
            WellnessCheckin.clinic_id == clinic_id,
            PhoneBinding.clinic_id == clinic_id,
            PhoneBinding.phone_e164_bidx == sender_bidx,
            PhoneBinding.revoked_at.is_(None),
            WellnessCheckin.status.in_((WellnessStatus.SENT, WellnessStatus.REPLIED)),
            WellnessCheckin.sent_at >= now - LATE_WINDOW,
        )
        .order_by(WellnessCheckin.sent_at.desc())
        .limit(1)
    )
    if checkin_id is None:
        return None
    # Locked, and waited for: of two replies at once the second joins the case of the first.
    checkin = await session.get_one(WellnessCheckin, checkin_id, with_for_update=True)

    recent = now - (checkin.replied_at or checkin.sent_at or now) <= REPLY_WINDOW
    if await _appointment_message_since(session, checkin):
        mine = recent and not reading.answers_appointment
    else:
        mine = recent or not reading.names_appointment
    if not mine:
        return None

    checkin.status = WellnessStatus.REPLIED
    checkin.replied_at = now
    if reading.opts_out:
        await identity.withdraw_messaging(
            session, clinic_id=clinic_id, patient_id=checkin.patient_id, now=now
        )
        await service.cancel_for_patient(
            session, clinic_id=clinic_id, patient_id=checkin.patient_id
        )

    reply = text.strip() or UNREADABLE
    open_case = await session.scalar(
        select(Escalation)
        .where(
            Escalation.clinic_id == clinic_id,
            Escalation.patient_id == checkin.patient_id,
            Escalation.reason == EscalationReason.WELLNESS_REPLY,
            Escalation.status == EscalationStatus.OPEN,
            Escalation.context["checkin_id"].astext == str(checkin.id),
        )
        .with_for_update()
    )
    if open_case is None:
        escalation = Escalation(
            clinic_id=clinic_id,
            patient_id=checkin.patient_id,
            reason=EscalationReason.WELLNESS_REPLY,
            detail_es=_DETAIL,
            context={"checkin_id": str(checkin.id)},
            patient_reply=reply,
        )
        session.add(escalation)
    else:
        escalation = open_case
        escalation.patient_reply = f"{escalation.patient_reply}\n\n{reply}"
    if reading.opts_out:
        escalation.detail_es = _DETAIL_OPT_OUT
    await session.flush()
    await record_access(
        session,
        AccessAction.CREATE if open_case is None else AccessAction.UPDATE,
        Access(
            resource="escalations",
            resource_id=str(escalation.id),
            patient_id=checkin.patient_id,
        ),
    )

    name = await session.scalar(select(Clinic.name).where(Clinic.id == clinic_id))
    return WellnessReply(
        patient_id=checkin.patient_id,
        checkin_id=checkin.id,
        escalation_id=escalation.id,
        # Never to somebody who asked, now or before, not to be written to.
        acknowledge=open_case is None
        and await identity.has_live_consent(
            session,
            clinic_id=clinic_id,
            patient_id=checkin.patient_id,
            purpose=ConsentPurpose.WELLNESS_CHECKINS,
            channels=(ConsentChannel.WHATSAPP, ConsentChannel.ANY),
        ),
        ack_template=templates.ACK_TEMPLATE,
        ack_params=templates.ack_params(name or ""),
    )
