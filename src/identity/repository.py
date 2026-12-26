"""Queries for consents and phone bindings.

Every function takes the clinic explicitly; row-level security enforces the same
boundary in the database. Consents and bindings are patient data, so every
function records one audit entry per record returned or changed, and none of them
returns records belonging to a soft-deleted patient. The ones that take a `Patient`
trust that the caller found it active.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Collection
from dataclasses import dataclass

from sqlalchemy import func, select, true
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_accesses
from src.core.crypto import blind_index
from src.core.pagination import PageRequest, PageResult, fetch_page
from src.identity.models import (
    BindingRelationship,
    Consent,
    ConsentChannel,
    ConsentPurpose,
    EvidenceKind,
    PhoneBinding,
)
from src.registry.models import Patient


@dataclass(frozen=True, slots=True)
class HandsetMember:
    binding: PhoneBinding
    given_names: str
    family_names: str


@dataclass(frozen=True, slots=True)
class SharedHandset:
    """One phone number bound to more than one patient (ADR-18).

    `reference` is the first 6 bytes of the number's blind index in hex. It
    groups members without revealing the number, and is stable only while the
    blind-index key is unchanged.
    """

    reference: str
    members: list[HandsetMember]


async def _record_consents(session: AsyncSession, consents: list[Consent]) -> None:
    await record_accesses(
        session,
        AccessAction.READ,
        [
            Access(resource="consents", resource_id=str(c.id), patient_id=c.patient_id)
            for c in consents
        ],
    )


async def list_consents(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    page: PageRequest,
    patient_id: uuid.UUID | None = None,
    purpose: ConsentPurpose | None = None,
    active_only: bool = False,
) -> PageResult[Consent]:
    statement = (
        select(Consent)
        .join(Patient, Patient.id == Consent.patient_id)
        .where(Consent.clinic_id == clinic_id, Patient.deleted_at.is_(None))
        .order_by(Consent.granted_at, Consent.id)
    )
    if patient_id is not None:
        statement = statement.where(Consent.patient_id == patient_id)
    if purpose is not None:
        statement = statement.where(Consent.purpose == purpose)
    if active_only:
        statement = statement.where(Consent.revoked_at.is_(None))
    rows, total = await fetch_page(session, statement, page)
    consents = [row[0] for row in rows]
    await _record_consents(session, consents)
    return PageResult(items=consents, total=total, limit=page.limit, offset=page.offset)


async def list_patient_consents(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> list[Consent]:
    result = await session.scalars(
        select(Consent)
        .join(Patient, Patient.id == Consent.patient_id)
        .where(
            Consent.clinic_id == clinic_id,
            Consent.patient_id == patient_id,
            Patient.deleted_at.is_(None),
        )
        .order_by(Consent.granted_at)
    )
    consents = list(result.all())
    await _record_consents(session, consents)
    return consents


async def has_live_consent(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    patient_id: uuid.UUID,
    purpose: ConsentPurpose,
    channels: Collection[ConsentChannel] = tuple(ConsentChannel),
) -> bool:
    """Whether the patient authorizes this purpose today, on any of these channels.

    Answers yes or no and returns no record, so it leaves no audit entry.
    """
    found = await session.scalar(
        select(Consent.id)
        .where(
            Consent.clinic_id == clinic_id,
            Consent.patient_id == patient_id,
            Consent.purpose == purpose,
            Consent.channel.in_(channels),
            Consent.revoked_at.is_(None),
        )
        .limit(1)
    )
    return found is not None


async def record_consent(
    session: AsyncSession,
    *,
    patient: Patient,
    purpose: ConsentPurpose,
    channel: ConsentChannel,
    evidence_kind: EvidenceKind,
    evidence_ref: str | None,
    policy_version: str,
    now: dt.datetime,
) -> Consent:
    """An authorization the patient has just given to a member of staff."""
    consent = Consent(
        clinic_id=patient.clinic_id,
        patient_id=patient.id,
        purpose=purpose,
        channel=channel,
        granted_at=now,
        evidence_kind=evidence_kind,
        evidence_ref=evidence_ref,
        policy_version=policy_version,
    )
    session.add(consent)
    await session.flush()
    await record_accesses(
        session,
        AccessAction.CREATE,
        [Access(resource="consents", resource_id=str(consent.id), patient_id=patient.id)],
    )
    return consent


async def withdraw_messaging(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID, now: dt.datetime
) -> bool:
    """The patient asked for no more messages: of appointments or of wellness check-ins, because
    "no quiero más mensajes" does not tell one from the other. Whether there was any to revoke."""
    revoked = [
        await withdraw_consents(
            session, clinic_id=clinic_id, patient_id=patient_id, purpose=purpose, now=now
        )
        for purpose in (ConsentPurpose.APPOINTMENT_MESSAGING, ConsentPurpose.WELLNESS_CHECKINS)
    ]
    return any(revoked)


async def withdraw_consents(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    patient_id: uuid.UUID,
    purpose: ConsentPurpose | None,
    now: dt.datetime,
) -> list[Consent]:
    """Revoke every live consent of one purpose, or of all with None, and return those revoked.

    The row is kept and dated rather than deleted: it is the record that the
    patient once agreed and then withdrew, and the consent gate reads
    `revoked_at` to tell a patient who opted out from one who never opted in.
    Already-revoked rows are left alone, so a second request changes nothing.
    """
    consents = list(
        (
            await session.scalars(
                select(Consent)
                .where(
                    Consent.clinic_id == clinic_id,
                    Consent.patient_id == patient_id,
                    true() if purpose is None else Consent.purpose == purpose,
                    Consent.revoked_at.is_(None),
                )
                .with_for_update()
            )
        ).all()
    )
    for consent in consents:
        # The CHECK constraint requires revoked_at >= granted_at, and a consent
        # recorded with a future grant date must still be revocable today.
        consent.revoked_at = max(now, consent.granted_at)
    await session.flush()
    await record_accesses(
        session,
        AccessAction.UPDATE,
        [
            Access(
                resource="consents",
                resource_id=str(c.id),
                patient_id=c.patient_id,
                detail={"changed": "revoked_at"},
            )
            for c in consents
        ],
    )
    return consents


async def move_phone(
    session: AsyncSession, *, patient: Patient, phone_e164: str, now: dt.datetime
) -> None:
    """Recognise the patient at this number, and no longer at the one their record holds.

    Call it before the record changes, because that is where the old number is. Only this
    patient's bindings are touched: a relative who shares the old number is still recognised
    at it (ADR-18). A new binding keeps the relationship of the one it replaces and is not
    marked verified, because all that happened is that somebody typed it.
    """
    own = await session.scalars(
        select(PhoneBinding).where(
            PhoneBinding.clinic_id == patient.clinic_id, PhoneBinding.patient_id == patient.id
        )
    )
    bindings = {binding.phone_e164_bidx: binding for binding in own}
    index = blind_index(phone_e164)
    old, new = bindings.get(patient.phone_e164_bidx or b""), bindings.get(index)

    if new is None:
        new = PhoneBinding(
            clinic_id=patient.clinic_id,
            phone_e164_bidx=index,
            patient_id=patient.id,
            relationship_kind=old.relationship_kind if old else BindingRelationship.SELF,
        )
        session.add(new)
        await session.flush()
        await record_accesses(
            session,
            AccessAction.CREATE,
            [Access(resource="phone_bindings", resource_id=str(new.id), patient_id=patient.id)],
        )

    changed = []
    if new.revoked_at is not None:
        new.revoked_at = None
        changed.append(new)
    if old is not None and old is not new and old.revoked_at is None:
        old.revoked_at = now
        changed.append(old)
    await record_accesses(
        session,
        AccessAction.UPDATE,
        [
            Access(
                resource="phone_bindings",
                resource_id=str(binding.id),
                patient_id=patient.id,
                detail={"changed": "revoked_at"},
            )
            for binding in changed
        ],
    )


async def revoke_phones(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID, now: dt.datetime
) -> None:
    """Stop recognising this patient at any number. A relative who shares one still is."""
    bindings = (
        await session.scalars(
            select(PhoneBinding).where(
                PhoneBinding.clinic_id == clinic_id,
                PhoneBinding.patient_id == patient_id,
                PhoneBinding.revoked_at.is_(None),
            )
        )
    ).all()
    for binding in bindings:
        binding.revoked_at = now
    await record_accesses(
        session,
        AccessAction.UPDATE,
        [
            Access(
                resource="phone_bindings",
                resource_id=str(binding.id),
                patient_id=patient_id,
                detail={"changed": "revoked_at"},
            )
            for binding in bindings
        ],
    )


async def list_patient_bindings(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> list[PhoneBinding]:
    result = await session.scalars(
        select(PhoneBinding)
        .join(Patient, Patient.id == PhoneBinding.patient_id)
        .where(
            PhoneBinding.clinic_id == clinic_id,
            PhoneBinding.patient_id == patient_id,
            Patient.deleted_at.is_(None),
        )
        .order_by(PhoneBinding.created_at)
    )
    bindings = list(result.all())
    await record_accesses(
        session,
        AccessAction.READ,
        [
            Access(resource="phone_bindings", resource_id=str(b.id), patient_id=b.patient_id)
            for b in bindings
        ],
    )
    return bindings


async def list_shared_handsets(
    session: AsyncSession, *, clinic_id: uuid.UUID
) -> list[SharedHandset]:
    """Numbers with more than one unrevoked binding to an active patient of the clinic."""
    shared_numbers = (
        select(PhoneBinding.phone_e164_bidx)
        .join(Patient, Patient.id == PhoneBinding.patient_id)
        .where(
            PhoneBinding.clinic_id == clinic_id,
            PhoneBinding.revoked_at.is_(None),
            Patient.deleted_at.is_(None),
        )
        .group_by(PhoneBinding.phone_e164_bidx)
        .having(func.count() > 1)
    )
    rows = await session.execute(
        select(PhoneBinding, Patient.given_names, Patient.family_names)
        .join(Patient, Patient.id == PhoneBinding.patient_id)
        .where(
            PhoneBinding.clinic_id == clinic_id,
            PhoneBinding.revoked_at.is_(None),
            Patient.deleted_at.is_(None),
            PhoneBinding.phone_e164_bidx.in_(shared_numbers),
        )
        .order_by(PhoneBinding.phone_e164_bidx, PhoneBinding.created_at)
    )

    groups: dict[bytes, list[HandsetMember]] = {}
    for binding, given, family in rows.tuples():
        groups.setdefault(binding.phone_e164_bidx, []).append(
            HandsetMember(binding=binding, given_names=given, family_names=family)
        )

    await record_accesses(
        session,
        AccessAction.READ,
        [
            Access(
                resource="phone_bindings",
                resource_id=str(member.binding.id),
                patient_id=member.binding.patient_id,
            )
            for members in groups.values()
            for member in members
        ],
    )
    return [
        SharedHandset(reference=bidx[:6].hex(), members=members) for bidx, members in groups.items()
    ]
