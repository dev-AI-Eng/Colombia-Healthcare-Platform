"""Queries for clinics, locations, doctors and patients.

Every function that reads clinic data takes the clinic explicitly. Row-level
security enforces the same boundary in the database (see src/core/tenancy.py),
so a mistake here returns nothing rather than another clinic's data.

Functions that return patient rows record one audit entry per patient returned,
in the caller's transaction. `patients_by_id` and `lock_patient` are the exceptions,
and say why.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from collections.abc import Collection, Mapping
from datetime import datetime
from typing import Any, Final

from sqlalchemy import ColumnElement, Select, exists, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.core.crypto import blind_index
from src.core.pagination import PageRequest, PageResult, fetch_page
from src.core.text import LIKE_ESCAPE, contains_pattern
from src.registry.models import Clinic, Doctor, Location, Patient, PatientDeletionReason

#: How many patients a search by name shows. More than this is a search to narrow, not a
#: list to page through, and the total says so.
NAME_MATCHES_SHOWN: Final = 20


def not_deleted(
    patient_id: InstrumentedAttribute[uuid.UUID] | InstrumentedAttribute[uuid.UUID | None],
) -> ColumnElement[bool]:
    """The row does not belong to a soft-deleted patient. True for a row with no patient yet."""
    return ~exists().where(Patient.id == patient_id, Patient.deleted_at.is_not(None))


async def list_clinics(session: AsyncSession) -> list[Clinic]:
    """All clinics. Not clinic data, and used to choose a clinic to work in."""
    return list((await session.scalars(select(Clinic).order_by(Clinic.name))).all())


async def get_clinic(session: AsyncSession, clinic_id: uuid.UUID) -> Clinic | None:
    return await session.get(Clinic, clinic_id)


async def list_locations(session: AsyncSession, *, clinic_id: uuid.UUID) -> list[Location]:
    statement = select(Location).where(Location.clinic_id == clinic_id).order_by(Location.name)
    return list((await session.scalars(statement)).all())


async def list_doctors(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    page: PageRequest,
    specialty: str | None = None,
) -> PageResult[Doctor]:
    statement = (
        select(Doctor)
        .where(Doctor.clinic_id == clinic_id)
        .order_by(Doctor.specialty, Doctor.full_name, Doctor.id)
    )
    if specialty:
        statement = statement.where(
            Doctor.specialty.ilike(contains_pattern(specialty), escape=LIKE_ESCAPE)
        )
    rows, total = await fetch_page(session, statement, page)
    return PageResult(
        items=[row[0] for row in rows], total=total, limit=page.limit, offset=page.offset
    )


async def get_doctor(
    session: AsyncSession, *, clinic_id: uuid.UUID, doctor_id: uuid.UUID
) -> Doctor | None:
    doctor: Doctor | None = await session.scalar(
        select(Doctor).where(Doctor.id == doctor_id, Doctor.clinic_id == clinic_id)
    )
    return doctor


def _active_patients(clinic_id: uuid.UUID) -> Select[tuple[Patient]]:
    """The clinic's patients who were not deleted: what every query below starts from."""
    return select(Patient).where(Patient.clinic_id == clinic_id, Patient.deleted_at.is_(None))


def _access(patient: Patient, **more: Any) -> Access:
    return Access(resource="patients", resource_id=str(patient.id), patient_id=patient.id, **more)


async def list_patients(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    page: PageRequest,
    name: str | None = None,
    phone_e164: str | None = None,
    document_number: str | None = None,
    query: str | None = None,
) -> PageResult[Patient]:
    """Active patients of the clinic, oldest first; by name, the first matches in name order.

    `phone_e164` and `document_number` are exact matches through the blind indexes. `name` is
    a part of the name (`_named`), and `query` a part of the name, the document or the phone
    (`_matching`, the search box that suggests while staff type); `page` applies to neither.

    A search is recorded even when it finds nobody, because whether somebody is a patient here
    is itself something a search tells. What was typed is not recorded.
    """
    statement = _active_patients(clinic_id)
    if phone_e164:
        statement = statement.where(Patient.phone_e164_bidx == blind_index(phone_e164))
    if document_number:
        statement = statement.where(Patient.document_number_bidx == blind_index(document_number))

    if name or query:
        page = PageRequest(limit=NAME_MATCHES_SHOWN)
        matches = (
            await _named(session, statement, name)
            if name
            else await _matching(session, statement, query or "")
        )
        total = len(matches)
        shown = await patients_by_id(
            session, clinic_id=clinic_id, patient_ids=matches[: page.limit]
        )
        patients = [shown[found] for found in matches[: page.limit] if found in shown]
    else:
        rows, total = await fetch_page(
            session, statement.order_by(Patient.created_at, Patient.id), page
        )
        patients = [row[0] for row in rows]

    accesses = [_access(patient) for patient in patients]
    typed = {
        "name": name,
        "phone": phone_e164,
        "document_number": document_number,
        "query": query,
    }
    if search := ", ".join(field for field, value in typed.items() if value):
        accesses.insert(0, Access(resource="patients", detail={"search": search, "matches": total}))
    await record_accesses(session, AccessAction.READ, accesses)
    return PageResult(items=patients, total=total, limit=page.limit, offset=page.offset)


def _plain(text: str) -> str:
    """Without accents or case, to compare: "Núñez" and "nunez" are the same search."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


async def _named(
    session: AsyncSession, statement: Select[tuple[Patient]], name: str
) -> list[uuid.UUID]:
    """The patients whose full name holds every word of `name`, in name order.

    Each word may be part of one ("fer gom" finds Fernanda Gómez), in any order.
    """
    # ponytail: decrypts every name of the clinic on each search, because an encrypted name
    # has nothing to search by. When a clinic outgrows it, a table of blind-indexed name
    # tokens is the way out, at the price of matching whole words or fixed prefixes only.
    names = await session.execute(
        statement.with_only_columns(Patient.id, Patient.given_names, Patient.family_names)
    )
    words = re.findall(r"\w+", _plain(name))
    matches = []
    for patient_id, given, family in names.tuples():
        full_name = _plain(f"{given} {family}")
        if all(word in full_name for word in words):
            matches.append((full_name, patient_id))
    return [patient_id for _, patient_id in sorted(matches)]


async def _matching(
    session: AsyncSession, statement: Select[tuple[Patient]], query: str
) -> list[uuid.UUID]:
    """The patients whose name, document or phone holds every word of `query`, in name order.

    The client's point 13: one box, suggestions while typing, and no need for the whole number
    or the "+57". A word of digits matches anywhere in the document or the phone ("2233" finds
    +57 300 111 2233); any other word matches the name or the document ("ab12" finds a
    passport). Same cost and the same reason as `_named`: an encrypted value has nothing to
    search by, so the clinic's values are opened in memory and nothing of them is kept.
    """
    rows = await session.execute(
        statement.with_only_columns(
            Patient.id,
            Patient.given_names,
            Patient.family_names,
            Patient.document_number,
            Patient.phone_e164,
        )
    )
    words = re.findall(r"\w+", _plain(query))
    matches = []
    for patient_id, given, family, document, phone in rows.tuples():
        full_name = _plain(f"{given} {family}")
        document_text = _plain(document or "")
        phone_digits = re.sub(r"\D", "", phone or "")
        if all(
            (word in document_text or word in phone_digits)
            if word.isdigit()
            else (word in full_name or word in document_text)
            for word in words
        ):
            matches.append((full_name, patient_id))
    return [patient_id for _, patient_id in sorted(matches)]


async def get_patient(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> Patient | None:
    """An active patient of the clinic. Records the access only when one is returned."""
    patient = await session.scalar(_active_patients(clinic_id).where(Patient.id == patient_id))
    if patient is not None:
        await record_access(session, AccessAction.READ, _access(patient))
    return patient


async def disclose_patient(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    patient_id: uuid.UUID,
    fields: Collection[str],
    case_id: uuid.UUID | None,
) -> Patient | None:
    """An active patient whose `fields` are about to be shown to a person in full (ADR-13).

    The entry names the fields that hold something, and the pending case it was for.
    """
    patient = await session.scalar(_active_patients(clinic_id).where(Patient.id == patient_id))
    if patient is not None:
        shown = tuple(field for field in fields if getattr(patient, field) is not None)
        detail = {"case": str(case_id)} if case_id else None
        await record_access(
            session,
            AccessAction.DISCLOSE,
            _access(patient, fields_disclosed=shown, detail=detail),
        )
    return patient


async def lock_patient(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> Patient | None:
    """An active patient, held until the transaction ends, for a change to what they have here.

    Records nothing: whoever makes the change records it. `key_share`, so that an appointment
    being booked for them at that moment does not deadlock with it (see accounts/service.py).
    """
    patient: Patient | None = await session.scalar(
        _active_patients(clinic_id).where(Patient.id == patient_id).with_for_update(key_share=True)
    )
    return patient


async def update_patient(
    session: AsyncSession, patient: Patient, values: Mapping[str, str | None]
) -> None:
    """Correct a patient returned by `lock_patient`.

    The entry names the fields that changed, never a value. A correction that changes nothing
    is recorded as what it was: a look at the patient.
    """
    changed = [field for field, value in values.items() if getattr(patient, field) != value]
    for field in changed:
        setattr(patient, field, values[field])
    patient.phone_e164_bidx = blind_index(patient.phone_e164) if patient.phone_e164 else None
    await record_access(
        session,
        AccessAction.UPDATE if changed else AccessAction.READ,
        _access(patient, detail={"changed": ", ".join(changed)} if changed else None),
    )


async def delete_patient(
    session: AsyncSession,
    patient: Patient,
    *,
    reason: PatientDeletionReason,
    scans_erased: bool,
    now: datetime,
) -> None:
    """Mark a patient returned by `lock_patient` as deleted: no query returns them again.

    The row stays, encrypted, because the appointments they had name it.
    """
    patient.deleted_at = now
    await record_access(
        session,
        AccessAction.DELETE,
        _access(patient, detail={"reason_code": reason.value, "scans_erased": scans_erased}),
    )


async def patients_by_id(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, Patient]:
    """The active patients among these ids, to put a name to rows already read.

    Records nothing itself, unlike the functions above: the caller has recorded reading the
    rows that name them. The audit screen is why. An entry per patient shown would make every
    look at the log add a page to it.
    """
    if not patient_ids:
        return {}
    found = await session.scalars(_active_patients(clinic_id).where(Patient.id.in_(patient_ids)))
    return {patient.id: patient for patient in found}
