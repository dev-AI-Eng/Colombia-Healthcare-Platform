"""Queries for clinics, locations, doctors and patients.

Every function that reads clinic data takes the clinic explicitly. Row-level
security enforces the same boundary in the database (see src/core/tenancy.py),
so a mistake here returns nothing rather than another clinic's data.

Functions that return patient rows record one audit entry per patient returned,
in the caller's transaction.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from typing import Final

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.core.crypto import blind_index
from src.core.pagination import PageRequest, PageResult, fetch_page
from src.core.text import LIKE_ESCAPE, contains_pattern
from src.registry.models import Clinic, Doctor, Location, Patient

#: How many patients a search by name shows. More than this is a search to narrow, not a
#: list to page through, and the total says so.
NAME_MATCHES_SHOWN: Final = 20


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


async def list_patients(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    page: PageRequest,
    name: str | None = None,
    phone_e164: str | None = None,
    document_number: str | None = None,
) -> PageResult[Patient]:
    """Active patients of the clinic, oldest first; by name, the first matches in name order.

    `phone_e164` and `document_number` are exact matches through the blind indexes. `name` is
    a part of the name (`_named`), and `page` does not apply to it.

    A search is recorded even when it finds nobody, because whether somebody is a patient here
    is itself something a search tells. What was typed is not recorded.
    """
    statement = select(Patient).where(Patient.clinic_id == clinic_id, Patient.deleted_at.is_(None))
    if phone_e164:
        statement = statement.where(Patient.phone_e164_bidx == blind_index(phone_e164))
    if document_number:
        statement = statement.where(Patient.document_number_bidx == blind_index(document_number))

    if name:
        page = PageRequest(limit=NAME_MATCHES_SHOWN)
        matches = await _named(session, statement, name)
        total = len(matches)
        shown = {
            patient.id: patient
            for patient in await session.scalars(
                statement.where(Patient.id.in_(matches[: page.limit]))
            )
        }
        patients = [shown[found] for found in matches[: page.limit] if found in shown]
    else:
        rows, total = await fetch_page(
            session, statement.order_by(Patient.created_at, Patient.id), page
        )
        patients = [row[0] for row in rows]

    accesses = [
        Access(resource="patients", resource_id=str(p.id), patient_id=p.id) for p in patients
    ]
    if name or phone_e164 or document_number:
        accesses.insert(0, Access(resource="patients", resource_id="search"))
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


async def get_patient(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> Patient | None:
    """An active patient of the clinic. Records the access only when one is returned."""
    patient = await session.scalar(
        select(Patient).where(
            Patient.id == patient_id,
            Patient.clinic_id == clinic_id,
            Patient.deleted_at.is_(None),
        )
    )
    if patient is None:
        return None
    await record_access(
        session,
        AccessAction.READ,
        Access(resource="patients", resource_id=str(patient.id), patient_id=patient.id),
    )
    return patient
