"""The no-reply ladder (M4): WhatsApp reminder, then SMS or email, then a person.

    Rev3, M4 deliverable: "Fallback-channel escalation logic (e.g., no response on
    primary channel after N hours)."

Three steps, each measured from the one before, every N hours (`no_response_hours` in
the clinic's settings, 6 by default):

1. The WhatsApp reminder goes out (`reminder_dispatch`), which sets `reminded_at`.
2. N hours later, still no message from the patient and the appointment still neither
   confirmed nor cancelled: the reminder again by **SMS**, or by **email** when there is
   no SMS sender, each only where the patient consented to that channel (ADR-19). This
   sets `fallback_sent_at`. When neither channel is possible the ladder goes straight
   to step 3, because waiting another N hours for a message that cannot be sent only
   shortens the time staff have to call.
3. N hours after the fallback, still nothing: a staff case (`no_response`), one per
   appointment, enforced by a partial unique index. With it, where the patient's
   recorded authorization covers it, their emergency contact gets a "please contact the
   clinic" notice on WhatsApp, with nothing about the patient or the appointment.

Any message from the patient stops the ladder (`reminders.record_reply`), as does
confirming, cancelling or moving the appointment, and the appointment's start: a case
raised after the visit helps nobody.

The fallback text is `templates.FALLBACK_REMINDER`, minimal detail whatever the clinic's
reminder setting, and like every templated message it passes deterministic validation
before it is sent (rule 1). Neither SMS nor email is read for replies: the text sends the
patient back to WhatsApp or to the clinic's phone.

A provider failure on the fallback leaves it undone, so the next sweep tries it again, as
the reminder dispatcher does. The emergency-contact notice is tried once: by then the
staff case is open, and a person decides what happens next.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass
from typing import Any, Final, Literal

from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction, ActorKind, AuditContext, audit_context
from src.audit.service import Access, record_access, record_accesses
from src.channels import dispatch
from src.channels.provider import Provider, TextSender
from src.conversation import appointment_facts
from src.conversation import templates as T
from src.conversation.facts import VerifiedFacts
from src.conversation.validator import MessageKind, validate
from src.core.db import get_sessionmaker
from src.core.logging import get_logger
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.identity.models import Consent, ConsentChannel, ConsentPurpose
from src.registry.models import Patient
from src.scheduling.models import (
    Appointment,
    AppointmentStatus,
    Escalation,
    EscalationReason,
    EscalationStatus,
)

log = get_logger(__name__)

NO_RESPONSE_SETTING: Final = "no_response_hours"
DEFAULT_HOURS: Final = 6
#: A reminder goes out 24 to 48 hours ahead, so a step longer than a day would never be reached.
MAX_HOURS: Final = 24

#: The name Meta approves the emergency-contact notice under.
TEMPLATE_EMERGENCY_NOTICE: Final = "aviso_contacto_emergencia"


@dataclass(frozen=True)
class Senders:
    """Who can send what. Each is optional: a step whose sender is missing is skipped."""

    sms: TextSender | None = None
    email: TextSender | None = None
    #: The WhatsApp provider, for the emergency-contact notice.
    whatsapp: Provider | None = None


@dataclass(frozen=True)
class LadderOutcome:
    fallbacks: int = 0
    escalated: int = 0
    notices: int = 0
    #: A provider refused or failed: the step stays undone for the next sweep.
    failed: int = 0


def step_hours(config: dict[str, Any]) -> dt.timedelta:
    """The clinic's N, as whole hours from 1 to `MAX_HOURS`; anything else is the default."""
    value = config.get(NO_RESPONSE_SETTING)
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= MAX_HOURS:
        return dt.timedelta(hours=value)
    return dt.timedelta(hours=DEFAULT_HOURS)


async def _consents(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> set[tuple[ConsentPurpose, ConsentChannel]]:
    rows = (
        await session.execute(
            select(Consent.purpose, Consent.channel).where(
                Consent.clinic_id == clinic_id,
                Consent.patient_id == patient_id,
                Consent.revoked_at.is_(None),
            )
        )
    ).all()
    return {(purpose, channel) for purpose, channel in rows}


def _allows(
    consents: set[tuple[ConsentPurpose, ConsentChannel]],
    purpose: ConsentPurpose,
    channel: ConsentChannel,
) -> bool:
    return (purpose, channel) in consents or (purpose, ConsentChannel.ANY) in consents


async def _facts(
    session: AsyncSession, *, clinic_id: uuid.UUID, appointment: Appointment
) -> tuple[VerifiedFacts, dict[str, Any]]:
    builder, config = await appointment_facts.clinic_facts(session, clinic_id=clinic_id)
    start, end = appointment.during.lower, appointment.during.upper
    builder.set(
        appointment_starts_at=start,
        appointment_duration_minutes=(
            int((end - start).total_seconds() // 60) if start and end else None
        ),
    )
    return builder.build(), config


def _approved(template: str, facts: VerifiedFacts, kind: MessageKind) -> str | None:
    """The rendered text if every fact is there and the gate approves it, else None."""
    try:
        text = T.render(template, facts)
    except T.MissingFact:
        return None
    return text if validate(text, facts, kind).approved else None


#: What the fallback step did: the channel it used, `none` when no channel could reach the
#: patient, or `failed` when one could and its provider failed.
FallbackResult = Literal["sms", "email", "none", "failed"]


async def _fallback(
    *,
    patient: Patient,
    consents: set[tuple[ConsentPurpose, ConsentChannel]],
    text: str,
    senders: Senders,
) -> FallbackResult:
    """SMS first, then email, each only with a sender, an address and the patient's consent."""
    options: tuple[tuple[FallbackResult, TextSender | None, str | None, ConsentChannel], ...] = (
        ("sms", senders.sms, patient.phone_e164, ConsentChannel.SMS),
        ("email", senders.email, patient.email, ConsentChannel.EMAIL),
    )
    for name, sender, address, channel in options:
        if sender is None or not address:
            continue
        if not _allows(consents, ConsentPurpose.APPOINTMENT_MESSAGING, channel):
            continue
        try:
            await asyncio.to_thread(sender.send_text, to=address, text=text)
        except Exception:
            log.exception("no_response.fallback_failed", channel=name)
            return "failed"
        return name
    return "none"


async def _escalate(
    session: AsyncSession, *, clinic_id: uuid.UUID, appointment: Appointment, fallback_sent: bool
) -> bool:
    """Open the case, once per appointment however many workers race for it."""
    start = appointment.during.lower
    local = start.astimezone(BOGOTA) if start else None
    when = (
        f" del {local.strftime('%d/%m/%Y')} a las {local.strftime('%I:%M %p').lstrip('0').lower()}"
        if local
        else ""
    )
    detail = (
        "El paciente no respondió al recordatorio de WhatsApp"
        + (" ni al recordatorio de respaldo por SMS o correo" if fallback_sent else "")
        + f" de la cita{when}. Llámelo para confirmar si asistirá."
    )
    created = (
        await session.execute(
            pg_insert(Escalation)
            .values(
                id=uuid.uuid4(),
                clinic_id=clinic_id,
                patient_id=appointment.patient_id,
                appointment_id=appointment.id,
                reason=EscalationReason.NO_RESPONSE,
                status=EscalationStatus.OPEN,
                detail_es=detail,
                context={
                    "appointment_start": start.isoformat() if start else None,
                    "reminded_at": appointment.reminded_at.isoformat()
                    if appointment.reminded_at
                    else None,
                    "fallback_sent_at": appointment.fallback_sent_at.isoformat()
                    if appointment.fallback_sent_at
                    else None,
                },
            )
            .on_conflict_do_nothing(
                index_elements=["clinic_id", "appointment_id"],
                index_where=and_(
                    Escalation.reason == EscalationReason.NO_RESPONSE,
                    Escalation.appointment_id.is_not(None),
                ),
            )
            .returning(Escalation.id)
        )
    ).scalar_one_or_none()
    if created is None:
        return False
    await record_access(
        session,
        AccessAction.CREATE,
        Access(resource="escalations", resource_id=str(created), patient_id=appointment.patient_id),
    )
    return True


async def _emergency_notice(
    session: AsyncSession,
    *,
    patient: Patient,
    consents: set[tuple[ConsentPurpose, ConsentChannel]],
    facts: VerifiedFacts,
    senders: Senders,
) -> bool | None:
    """The notice to the emergency contact. True sent, None not applicable, False failed."""
    if senders.whatsapp is None or not patient.secondary_contact_phone:
        return None
    if not _allows(consents, ConsentPurpose.EMERGENCY_CONTACT, ConsentChannel.WHATSAPP):
        return None
    if _approved(T.EMERGENCY_CONTACT_NOTICE, facts, MessageKind.FALLBACK) is None:
        return None
    # Reading the contact's number, and handing it to the provider, is a disclosure (rule 8).
    await record_access(
        session,
        AccessAction.DISCLOSE,
        Access(
            resource="patients",
            resource_id=str(patient.id),
            patient_id=patient.id,
            fields_disclosed=("secondary_contact_phone",),
        ),
    )
    try:
        await asyncio.to_thread(
            dispatch.send_template,
            senders.whatsapp,
            to=patient.secondary_contact_phone,
            template=TEMPLATE_EMERGENCY_NOTICE,
            params=T.meta_params(T.EMERGENCY_CONTACT_NOTICE, facts),
            # The patient's own recorded authorization for exactly this use, checked above.
            opted_in=True,
        )
    except Exception:
        log.exception("no_response.emergency_notice_failed", patient_id=str(patient.id))
        return False
    return True


async def climb(
    session: AsyncSession, *, clinic_id: uuid.UUID, now: dt.datetime, senders: Senders
) -> LadderOutcome:
    """Move every waiting appointment of this clinic one step. Commits nothing.

    The rows are locked `FOR UPDATE SKIP LOCKED`, so two workers divide them rather than
    both sending the same SMS; the case itself is guarded by its unique index as well.
    """
    _, config = await appointment_facts.clinic_facts(session, clinic_id=clinic_id)
    step = step_hours(config)
    already_escalated = exists().where(
        Escalation.clinic_id == Appointment.clinic_id,
        Escalation.appointment_id == Appointment.id,
        Escalation.reason == EscalationReason.NO_RESPONSE,
    )
    waiting = (
        await session.scalars(
            select(Appointment)
            .where(
                Appointment.clinic_id == clinic_id,
                # Confirmed, cancelled or moved: answered. Only a silent appointment climbs.
                Appointment.status == AppointmentStatus.SCHEDULED,
                Appointment.reminded_at.is_not(None),
                or_(
                    Appointment.patient_replied_at.is_(None),
                    Appointment.patient_replied_at < Appointment.reminded_at,
                ),
                func.lower(Appointment.during) > now,
                ~already_escalated,
                or_(
                    and_(
                        Appointment.fallback_sent_at.is_(None),
                        Appointment.reminded_at <= now - step,
                    ),
                    Appointment.fallback_sent_at <= now - step,
                ),
            )
            .order_by(func.lower(Appointment.during))
            .with_for_update(skip_locked=True)
        )
    ).all()
    if not waiting:
        return LadderOutcome()
    await record_accesses(
        session,
        AccessAction.READ,
        [
            Access(resource="appointments", resource_id=str(row.id), patient_id=row.patient_id)
            for row in waiting
        ],
    )

    fallbacks = escalated = notices = failed = 0
    for appointment in waiting:
        patient = await session.get(Patient, appointment.patient_id)
        if patient is None or patient.deleted_at is not None:
            continue
        consents = await _consents(session, clinic_id=clinic_id, patient_id=patient.id)
        facts, _ = await _facts(session, clinic_id=clinic_id, appointment=appointment)

        if appointment.fallback_sent_at is None:
            text = _approved(T.FALLBACK_REMINDER, facts, MessageKind.REMINDER)
            sent: FallbackResult = (
                "none"
                if text is None
                else await _fallback(patient=patient, consents=consents, text=text, senders=senders)
            )
            if sent == "failed":
                failed += 1
                continue
            if sent != "none":
                # The phone or the email was handed to a provider: a disclosure (rule 8).
                await record_access(
                    session,
                    AccessAction.DISCLOSE,
                    Access(
                        resource="patients",
                        resource_id=str(patient.id),
                        patient_id=patient.id,
                        fields_disclosed=("phone_e164",) if sent == "sms" else ("email",),
                    ),
                )
                appointment.fallback_sent_at = now
                fallbacks += 1
                continue
            # No channel can reach this patient: straight to a person, rather than
            # waiting N hours for a message that cannot be sent.

        if not await _escalate(
            session,
            clinic_id=clinic_id,
            appointment=appointment,
            fallback_sent=appointment.fallback_sent_at is not None,
        ):
            continue
        escalated += 1
        notice = await _emergency_notice(
            session, patient=patient, consents=consents, facts=facts, senders=senders
        )
        if notice is True:
            notices += 1
        elif notice is False:
            failed += 1

    await session.flush()
    return LadderOutcome(fallbacks=fallbacks, escalated=escalated, notices=notices, failed=failed)


async def sweep_clinic(
    *, clinic_id: uuid.UUID, now: dt.datetime, senders: Senders
) -> LadderOutcome:
    """One clinic's climb as the worker runs it: scoped, audited as the system, committed."""
    context = AuditContext(
        actor_kind=ActorKind.SYSTEM, actor_id="no_response_ladder", purpose="appointment_reminder"
    )
    with audit_context(context):
        async with get_sessionmaker()() as session:
            try:
                await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
                outcome = await climb(session, clinic_id=clinic_id, now=now, senders=senders)
                await session.commit()
            except Exception:
                await session.rollback()
                raise
    return outcome
