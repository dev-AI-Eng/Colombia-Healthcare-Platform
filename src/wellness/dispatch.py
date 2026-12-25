"""Send the wellness check-ins whose time has come (M7, ADR-06).

Mirrors `workers.reminder_dispatch`, but without the facts/validator pipeline:
the check-in is a fixed approved template whose only parameter is the clinic's
own name, so there is nothing generated and no patient fact to validate (rule 1
is satisfied by there being no patient data in the message at all).

Only patients with a live `wellness_checkins` consent on WhatsApp are sent to,
and the check is the query's, repeated per sweep, not a flag remembered here.
Rows are locked `FOR UPDATE SKIP LOCKED` so two workers divide the work, and the
whole sweep is one transaction so a lost lock never double-sends.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass

from sqlalchemy import ColumnElement, exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction, ActorKind, AuditContext, audit_context
from src.audit.service import Access, record_access
from src.channels import dispatch
from src.channels.provider import Provider
from src.core.db import get_sessionmaker
from src.core.logging import get_logger
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.identity.models import Consent, ConsentChannel, ConsentPurpose
from src.registry.models import Clinic, Patient
from src.wellness import templates
from src.wellness.models import WellnessCheckin, WellnessStatus

log = get_logger(__name__)


@dataclass(frozen=True)
class Outcome:
    sent: int = 0
    #: A provider failure; the row stays scheduled for the next sweep.
    failed: int = 0
    #: No phone on the patient; needs a record fixed, not a retry.
    skipped: int = 0


def _has_wellness_consent() -> ColumnElement[bool]:
    """The check-in's patient holds a live wellness consent on WhatsApp."""
    return exists().where(
        Consent.clinic_id == WellnessCheckin.clinic_id,
        Consent.patient_id == WellnessCheckin.patient_id,
        Consent.purpose == ConsentPurpose.WELLNESS_CHECKINS,
        Consent.channel.in_((ConsentChannel.WHATSAPP, ConsentChannel.ANY)),
        Consent.revoked_at.is_(None),
    )


async def dispatch_due(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    now: dt.datetime,
    provider: Provider,
    clinic_name: str,
) -> Outcome:
    """Send every check-in due for this clinic. Commits nothing; the caller owns the txn."""
    due = (
        await session.scalars(
            select(WellnessCheckin)
            .where(
                WellnessCheckin.clinic_id == clinic_id,
                WellnessCheckin.status == WellnessStatus.SCHEDULED,
                WellnessCheckin.scheduled_for <= now,
                _has_wellness_consent(),
            )
            .order_by(WellnessCheckin.scheduled_for)
            .with_for_update(skip_locked=True)
        )
    ).all()

    sent = failed = skipped = 0
    for checkin in due:
        patient = await session.get(Patient, checkin.patient_id)
        if patient is None or patient.deleted_at is not None or not patient.phone_e164:
            log.warning("wellness.no_contact", checkin_id=str(checkin.id))
            skipped += 1
            continue
        # Reading the phone to send is a patient-data read (rule 8).
        await record_access(
            session,
            AccessAction.READ,
            Access(resource="patients", resource_id=str(patient.id), patient_id=patient.id),
        )
        try:
            await asyncio.to_thread(
                dispatch.send_template,
                provider,
                to=patient.phone_e164,
                template=templates.CHECKIN_TEMPLATE,
                params=templates.checkin_params(clinic_name),
                # The query above admitted only consenting patients.
                opted_in=True,
            )
        except Exception:
            log.exception("wellness.send_failed", checkin_id=str(checkin.id))
            failed += 1
            continue
        checkin.status = WellnessStatus.SENT
        checkin.sent_at = now
        sent += 1
    await session.flush()
    return Outcome(sent=sent, failed=failed, skipped=skipped)


async def sweep_clinic(*, clinic_id: uuid.UUID, now: dt.datetime, provider: Provider) -> Outcome:
    """One clinic's wellness sweep: scoped, audited as the system, one transaction."""
    context = AuditContext(
        actor_kind=ActorKind.SYSTEM,
        actor_id="wellness_dispatcher",
        purpose="wellness_checkin",
    )
    with audit_context(context):
        async with get_sessionmaker()() as session:
            try:
                await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
                name = await session.scalar(select(Clinic.name).where(Clinic.id == clinic_id))
                outcome = await dispatch_due(
                    session,
                    clinic_id=clinic_id,
                    now=now,
                    provider=provider,
                    clinic_name=name or "",
                )
                await session.commit()
            except Exception:
                await session.rollback()
                raise
    return outcome
