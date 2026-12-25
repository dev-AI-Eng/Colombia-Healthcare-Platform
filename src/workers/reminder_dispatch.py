"""Send the first messages and reminders that are due (M4, ADR-06, ADR-19).

`scheduling.reminders` says which appointments are due which message and belong to a patient
with a live consent; it locks them with `FOR UPDATE SKIP LOCKED` so two workers divide the
work. This module is the dispatcher: for each one it builds the verified facts, renders the
approved text, passes it through the deterministic gate, sends it as a template (the clinic
starts the conversation, so no window exists), and only then marks it sent.

Reminders go first: they have an hour to keep. First messages take what is left of the
clinic's daily allowance (`DAILY_LIMIT_SETTING`), the nearest appointments first.

The one transaction per clinic sweep is deliberate. Committing after each message would
release the locks on the rest, and a second worker would send them again. The price is
at-least-once delivery: a crash after a send and before the commit repeats that message on
the next sweep. A provider message id and a transactional outbox would make it exactly-once;
until then the duplicate is bounded to one sweep per crash and never a missed one.

Nothing here decides what a message says: the wording is `templates.FIRST_MESSAGE` and
`templates.REMINDER`, approved by the client and to be approved by Meta, and what fills it is
read from records (rule 4).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction, ActorKind, AuditContext, audit_context
from src.audit.service import Access, record_access
from src.channels import dispatch
from src.channels.provider import Provider
from src.conversation import appointment_facts
from src.conversation import templates as T
from src.conversation.facts import VerifiedFacts
from src.conversation.validator import MessageKind, Verdict, validate
from src.core.db import get_sessionmaker
from src.core.logging import get_logger
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.registry.models import Patient
from src.scheduling import reminders
from src.scheduling.models import Appointment

log = get_logger(__name__)

#: The names the two texts are submitted to Meta under, from `templates.meta_body` so the
#: approved text and the one filled here cannot drift. Both approved by Meta on 22 December
#: 2026, category Utility, language `es`. A changed text is a new name, never an edit.
TEMPLATE_FIRST = "primer_mensaje_cita"
TEMPLATE_REMINDER = "recordatorio_cita_v2"

#: How many patients the clinic's number may write to first in 24 hours. Meta starts a number
#: at 250 and raises it with use, so a clinic whose limit was raised sets its own.
DAILY_LIMIT_SETTING = "whatsapp_daily_limit"
DEFAULT_DAILY_LIMIT = 250


def daily_limit(config: dict[str, Any]) -> int:
    value = config.get(DAILY_LIMIT_SETTING)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return DEFAULT_DAILY_LIMIT


@dataclass(frozen=True)
class Reminder:
    """One appointment's reminder, rendered and judged, ready to send or to show."""

    text: str
    #: The values of the Meta template, in order: what the provider is sent instead of `text`.
    params: tuple[str, ...]
    #: The name Meta approved the template under.
    template_name: str
    facts: VerifiedFacts
    #: The deterministic gate's decision on `text` (rule 1). Only an approved one is sent.
    verdict: Verdict


async def compose(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    appointment: Appointment,
    given_name: str | None,
    kind: reminders.ReminderKind,
) -> Reminder:
    """Build the verified facts, render the approved text, and pass it through the gate.

    The dispatcher and the review screen's simulator both call this, so the reminder the
    simulator shows is the one a patient would receive. Raises `T.MissingFact` when the
    template needs a fact the records do not hold.
    """
    builder, _ = await appointment_facts.clinic_facts(session, clinic_id=clinic_id)
    builder.set(
        **await appointment_facts.location_facts(
            session, clinic_id=clinic_id, location_id=appointment.location_id
        ),
        **await appointment_facts.doctor_facts(
            session, clinic_id=clinic_id, doctor_id=appointment.doctor_id
        ),
        patient_given_name=given_name,
        appointment_starts_at=appointment.during.lower,
        appointment_duration_minutes=_minutes(appointment),
    )
    facts = builder.build()
    template = T.FIRST_MESSAGE if kind == "first" else T.REMINDER
    text = T.render(template, facts)
    return Reminder(
        text=text,
        params=T.meta_params(template, facts),
        template_name=TEMPLATE_FIRST if kind == "first" else TEMPLATE_REMINDER,
        facts=facts,
        # Rule 1: templated text passes deterministic validation, with no third path.
        verdict=validate(text, facts, MessageKind.REMINDER),
    )


@dataclass(frozen=True)
class Outcome:
    sent: int = 0
    #: Left unsent for the next sweep: a provider failure, so the flag stays unset.
    failed: int = 0
    #: Not sent and not retried until someone fixes the record: no phone, a fact missing, or
    #: the gate refused the text.
    skipped: int = 0


async def dispatch_due(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    now: dt.datetime,
    provider: Provider,
) -> Outcome:
    """Send every message due for this clinic. Commits nothing: the caller owns the transaction."""
    sent = failed = skipped = 0
    _, config = await appointment_facts.clinic_facts(session, clinic_id=clinic_id)
    due_now = await reminders.reminders_due(session, clinic_id=clinic_id, now=now)
    used = await reminders.sent_in_last_day(session, clinic_id=clinic_id, now=now)
    due_now += await reminders.first_messages_due(
        session, clinic_id=clinic_id, now=now, limit=daily_limit(config) - used - len(due_now)
    )
    for due in due_now:
        appointment = await session.get(Appointment, due.appointment_id)
        patient = await session.get(Patient, due.patient_id)
        if appointment is None or patient is None or not patient.phone_e164:
            log.warning("reminder.no_contact", appointment_id=str(due.appointment_id))
            skipped += 1
            continue
        # Reading the phone is a patient-data read, whatever it is read for (rule 8).
        await record_access(
            session,
            AccessAction.READ,
            Access(resource="patients", resource_id=str(patient.id), patient_id=patient.id),
        )

        try:
            reminder = await compose(
                session,
                clinic_id=clinic_id,
                appointment=appointment,
                given_name=patient.given_names.split()[0] if patient.given_names else None,
                kind=due.kind,
            )
        except T.MissingFact as error:
            log.warning(
                "reminder.missing_fact", appointment_id=str(due.appointment_id), detail=str(error)
            )
            skipped += 1
            continue
        if not reminder.verdict.approved:
            log.warning("reminder.refused_by_gate", appointment_id=str(due.appointment_id))
            skipped += 1
            continue

        try:
            await asyncio.to_thread(
                dispatch.send_template,
                provider,
                to=patient.phone_e164,
                template=reminder.template_name,
                params=reminder.params,
                # `reminders_due` lists only patients with a live consent to appointment
                # messages, and the check is repeated by the query, not remembered here.
                opted_in=True,
            )
        except Exception:
            log.exception("reminder.send_failed", appointment_id=str(due.appointment_id))
            failed += 1
            continue
        await reminders.mark_sent(
            session, clinic_id=clinic_id, appointment_id=due.appointment_id, kind=due.kind, now=now
        )
        sent += 1
    return Outcome(sent=sent, failed=failed, skipped=skipped)


def _minutes(appointment: Appointment) -> int | None:
    start, end = appointment.during.lower, appointment.during.upper
    return int((end - start).total_seconds() // 60) if start and end else None


async def sweep_clinic(*, clinic_id: uuid.UUID, now: dt.datetime, provider: Provider) -> Outcome:
    """One clinic's sweep as the background worker runs it: scoped, audited as the system,
    one transaction, committed at the end.

    The audit context names who is reading patient data and why (rule 8); without it the
    reads refuse to run. A sweep that raises rolls back, including every flag it set, so a
    reminder whose send succeeded but whose commit did not is repeated, never lost.
    """
    context = AuditContext(
        actor_kind=ActorKind.SYSTEM,
        actor_id="reminder_dispatcher",
        purpose="appointment_reminder",
    )
    with audit_context(context):
        async with get_sessionmaker()() as session:
            try:
                await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
                outcome = await dispatch_due(
                    session, clinic_id=clinic_id, now=now, provider=provider
                )
                await session.commit()
            except Exception:
                await session.rollback()
                raise
    return outcome
