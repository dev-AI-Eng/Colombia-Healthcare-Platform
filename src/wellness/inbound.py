"""Intercept a patient's reply to a wellness check-in, before the graph sees it.

This is what keeps the wellness flow out of the generator/evaluator (ADR-06,
M7 exit criterion 1). The webhook calls `intercept` for every inbound message:
when the sender has a check-in that was sent to them recently and not yet
answered, the message is a wellness reply -- it is recorded for human staff as
an escalation and answered with the fixed acknowledgment template, and the graph
is never run for it. Otherwise `intercept` returns None and the message takes the
normal path.

A check-in is answered exactly once: the first reply marks it `replied`, so a
later message from the same handset goes to the graph as usual. The reply window
is the WhatsApp 24-hour session window, which the sent check-in opened.

`offers.escalate` is not imported here on purpose: `wellness` may import another
context's models and repository, not its service, so the escalation is created
and audited inline, exactly as `reminders` does for its own cases.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access
from src.identity.models import PhoneBinding
from src.registry.models import Clinic
from src.scheduling.models import Escalation, EscalationReason
from src.wellness import templates
from src.wellness.models import WellnessCheckin, WellnessStatus

#: How long after a check-in is sent a patient's message counts as its reply.
#: The sent template opened WhatsApp's 24-hour window; a reply within it is the
#: wellness reply, and a message after it is ordinary traffic for the graph.
REPLY_WINDOW = dt.timedelta(hours=24)


@dataclass(frozen=True)
class WellnessReply:
    """A handled wellness reply: what to acknowledge with, and the case raised."""

    patient_id: uuid.UUID
    checkin_id: uuid.UUID
    escalation_id: uuid.UUID
    ack_template: str
    ack_params: tuple[str, ...]


async def intercept(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    sender_bidx: bytes,
    text: str,
    now: dt.datetime,
) -> WellnessReply | None:
    """Return a handled wellness reply, or None to let the normal path run.

    The caller has already claimed the inbound message and scoped the clinic.
    """
    pending_id = await session.scalar(
        select(WellnessCheckin.id)
        .join(PhoneBinding, PhoneBinding.patient_id == WellnessCheckin.patient_id)
        .where(
            WellnessCheckin.clinic_id == clinic_id,
            PhoneBinding.clinic_id == clinic_id,
            PhoneBinding.phone_e164_bidx == sender_bidx,
            WellnessCheckin.status == WellnessStatus.SENT,
            WellnessCheckin.replied_at.is_(None),
            WellnessCheckin.sent_at >= now - REPLY_WINDOW,
        )
        .order_by(WellnessCheckin.sent_at.desc())
        .limit(1)
    )
    if pending_id is None:
        return None

    # Lock the row and re-check, so two near-simultaneous replies acknowledge once.
    checkin = await session.scalar(
        select(WellnessCheckin)
        .where(WellnessCheckin.id == pending_id)
        .with_for_update(skip_locked=True)
    )
    if checkin is None or checkin.status != WellnessStatus.SENT or checkin.replied_at is not None:
        return None

    checkin.status = WellnessStatus.REPLIED
    checkin.replied_at = now

    escalation = Escalation(
        clinic_id=clinic_id,
        patient_id=checkin.patient_id,
        reason=EscalationReason.WELLNESS_REPLY,
        detail_es=(
            "El paciente respondió a un chequeo de bienestar. "
            "Lea su mensaje y contáctelo; el sistema solo envió un acuse."
        ),
        context={"checkin_id": str(checkin.id)},
        patient_reply=text,
    )
    session.add(escalation)
    await session.flush()
    await record_access(
        session,
        AccessAction.CREATE,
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
        ack_template=templates.ACK_TEMPLATE,
        ack_params=templates.ack_params(name or ""),
    )
