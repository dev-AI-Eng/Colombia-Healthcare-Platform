"""Review routes for patients and appointments.

Every read is clinic-scoped and audited by the repositories.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, time, timedelta
from typing import Annotated, Final

from fastapi import APIRouter, HTTPException, Query, status

from src.api.dependencies import ClinicScopeDep, PageDep, SessionDep, require_found
from src.api.review.auth import UNMASKED_FIELDS, RoleDep
from src.api.review.patient_auth import canonical_phone
from src.api.review.schemas import (
    AppointmentOut,
    ConsentOut,
    Page,
    PatientDetail,
    PatientOut,
    PhoneBindingOut,
    to_page,
)
from src.audit.context import AccessAction
from src.audit.service import Access, record_accesses
from src.core.timezones import BOGOTA
from src.identity import repository as identity
from src.onboarding import normalizers
from src.registry import repository as registry
from src.scheduling import repository as scheduling
from src.scheduling.models import AppointmentStatus

router = APIRouter()


def _today() -> date:
    return datetime.now(BOGOTA).date()


async def _record_disclosure(session: SessionDep, patients: list[uuid.UUID]) -> None:
    """Record that full identifiers were shown to somebody.

    `disclose` rather than `read`, and naming the fields, because ADR-13's
    question is "who has seen a patient's cédula" and an ordinary read entry
    cannot answer it -- the log would show that somebody opened the patients
    screen, which every member of staff does.

    The repository has already recorded the read itself; this is the second,
    narrower entry that says what was uncovered.
    """
    if not patients:
        return
    await record_accesses(
        session,
        AccessAction.DISCLOSE,
        [
            Access(
                resource="patients",
                resource_id=str(patient_id),
                patient_id=patient_id,
                fields_disclosed=UNMASKED_FIELDS,
            )
            for patient_id in patients
        ],
    )


DOCUMENT_SPACING_REFUSED = (
    "El número de documento no puede llevar espacios ni guiones: escríbalo sin espacios ni guiones, "
    "solo con números y letras (por ejemplo 1020304050 o AB1234567)."
)


def _searchable_document(raw: str | None) -> str | None:
    """A typed document number in the form it is stored in.

    Run through the importer's own normalizer, so the form a patient is stored
    in and the form they are searched for in cannot drift apart: the dotted
    thousands form loses its dots, a passport is upper-cased, a float-shaped
    "1020304050.0" loses its ".0". Input the normalizer cannot make sense of
    falls back to the trimmed text, which matches nobody -- the right answer for
    a string that is not a document number.

    A space or a dash inside the number is refused with a 422 that says so (the
    client's decision on item 7 of the M3 report). It used to answer an empty
    list, which a receptionist reads as "this patient is not in the system".
    Leading and trailing spaces are trimmed first, as before.
    """
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    if normalizers.has_space_or_dash(text):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, DOCUMENT_SPACING_REFUSED)
    outcome = normalizers.document_number(text)
    return outcome.value if isinstance(outcome.value, str) else text


NAME_REFUSED: Final = "Escriba al menos dos letras del nombre o del apellido (máximo 80)."


def _searchable_name(raw: str | None) -> str | None:
    """Part of a name, long enough to narrow the list. An empty box is no search."""
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    if len(text) > 80 or sum(character.isalnum() for character in text) < 2:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, NAME_REFUSED)
    return text


@router.get("/patients", response_model=Page[PatientOut])
async def list_patients(
    session: SessionDep,
    scope: ClinicScopeDep,
    role: RoleDep,
    page: PageDep,
    name: Annotated[
        str | None,
        Query(description="Part of the name, in any order, with or without accents"),
    ] = None,
    phone: Annotated[
        str | None,
        Query(description="Exact phone number, written however staff write it"),
    ] = None,
    document_number: Annotated[
        str | None,
        Query(
            description=(
                "Exact document number: digits and letters, in any case, with or without dots. "
                "A space or a dash inside it is a 422."
            )
        ),
    ] = None,
) -> Page[PatientOut]:
    """Active patients of the clinic, oldest first; by name, the first 20 in name order.

    `phone` and `document_number` match exactly through the blind indexes. A name has none, so
    a search by name opens the clinic's names in memory and keeps nothing of them.

    What staff type is brought to the form the index was built from before it is
    looked up. A blind index of "300 111 2233" and of "+573001112233" are
    unrelated values, so without this a receptionist typing a number the way
    people say it, or a cédula the way Colombians write it ("1.020.304.050"),
    got an empty list that read as "no such patient". That is the failure this
    exists to prevent: an empty result is the one answer a search box must never
    give for a patient who is in the clinic.
    """
    result = await registry.list_patients(
        session,
        clinic_id=scope.clinic_id,
        page=page,
        name=_searchable_name(name),
        phone_e164=None if phone is None or not phone.strip() else canonical_phone(phone),
        document_number=_searchable_document(document_number),
    )
    today = _today()
    unmasked = role.sees_unmasked
    if unmasked:
        await _record_disclosure(session, [p.id for p in result.items])
    return to_page(
        result,
        [PatientOut.build(p, today=today, unmasked=unmasked) for p in result.items],
    )


@router.get("/patients/{patient_id}", response_model=PatientDetail)
async def get_patient(
    session: SessionDep,
    scope: ClinicScopeDep,
    role: RoleDep,
    patient_id: uuid.UUID,
) -> PatientDetail:
    """One patient with their consents, phone bindings and appointments."""
    patient = require_found(
        await registry.get_patient(session, clinic_id=scope.clinic_id, patient_id=patient_id),
        "Patient",
    )
    consents = await identity.list_patient_consents(
        session, clinic_id=scope.clinic_id, patient_id=patient_id
    )
    bindings = await identity.list_patient_bindings(
        session, clinic_id=scope.clinic_id, patient_id=patient_id
    )
    appointments = await scheduling.list_patient_appointments(
        session, clinic_id=scope.clinic_id, patient_id=patient_id
    )
    unmasked = role.sees_unmasked
    if unmasked:
        await _record_disclosure(session, [patient.id])
    return PatientDetail(
        **PatientOut.build(patient, today=_today(), unmasked=unmasked).model_dump(),
        consents=[ConsentOut.build(consent) for consent in consents],
        phone_bindings=[PhoneBindingOut.build(binding) for binding in bindings],
        appointments=[AppointmentOut.build(view) for view in appointments],
    )


@router.get("/appointments", response_model=Page[AppointmentOut])
async def list_appointments(
    session: SessionDep,
    scope: ClinicScopeDep,
    page: PageDep,
    doctor_id: uuid.UUID | None = None,
    patient_id: uuid.UUID | None = None,
    status_filter: Annotated[AppointmentStatus | None, Query(alias="status")] = None,
    date_from: Annotated[
        date | None, Query(description="First Bogotá calendar day to include")
    ] = None,
    date_to: Annotated[
        date | None, Query(description="Last Bogotá calendar day to include")
    ] = None,
) -> Page[AppointmentOut]:
    """Appointments ordered by start time. Date filters apply to the start time."""
    filters = scheduling.AppointmentFilter(
        clinic_id=scope.clinic_id,
        doctor_id=doctor_id,
        patient_id=patient_id,
        status=status_filter,
        starts_from=datetime.combine(date_from, time.min, tzinfo=BOGOTA) if date_from else None,
        starts_before=(
            datetime.combine(date_to + timedelta(days=1), time.min, tzinfo=BOGOTA)
            if date_to
            else None
        ),
    )
    result = await scheduling.list_appointments(session, page=page, filters=filters)
    return to_page(result, [AppointmentOut.build(view) for view in result.items])


@router.get("/appointments/{appointment_id}", response_model=AppointmentOut)
async def get_appointment(
    session: SessionDep, scope: ClinicScopeDep, appointment_id: uuid.UUID
) -> AppointmentOut:
    view = require_found(
        await scheduling.get_appointment(
            session, clinic_id=scope.clinic_id, appointment_id=appointment_id
        ),
        "Appointment",
    )
    return AppointmentOut.build(view)
