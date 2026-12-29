"""Patients: finding one, correcting their contact data, their authorizations; and appointments.

Every read and every change is clinic-scoped and audited by the repositories. Identifiers are
masked in every answer here but one: `show_contact`, for one patient at a time (ADR-13).
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, time, timedelta
from typing import Annotated, Final, Literal

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from src.api.dependencies import (
    AdminDep,
    ClinicScopeDep,
    Day,
    PageDep,
    SessionDep,
    UserDep,
    refuse,
    require_found,
)
from src.api.review.patient_auth import canonical_phone
from src.api.review.schemas import (
    AppointmentOut,
    ConsentOut,
    HistoryOut,
    Page,
    PatientContactOut,
    PatientDetail,
    PatientOut,
    PhoneBindingOut,
    to_page,
)
from src.api.review.users import EMAIL_SHAPE
from src.audit.context import AccessAction
from src.audit.service import Access
from src.core.timezones import BOGOTA
from src.documents import service as documents
from src.identity import repository as identity
from src.identity.models import ConsentChannel, ConsentPurpose, EvidenceKind
from src.onboarding import normalizers
from src.registry import repository as registry
from src.registry.models import PatientDeletionReason
from src.scheduling import repository as scheduling
from src.scheduling.models import AppointmentStatus
from src.surgical import repository as surgical
from src.surgical import service as surgeries
from src.wellness import service as wellness

router = APIRouter()


def _today() -> date:
    return datetime.now(BOGOTA).date()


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
    q: Annotated[
        str | None,
        Query(
            description="Part of the name, the document or the phone, as staff type it: the "
            "search box that suggests while typing. No need for the whole number or the +57."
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
        query=_searchable_name(q),
    )
    today = _today()
    return to_page(result, [PatientOut.build(p, today=today) for p in result.items])


@router.get("/patients/{patient_id}", response_model=PatientDetail)
async def get_patient(
    session: SessionDep,
    scope: ClinicScopeDep,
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
    return PatientDetail(
        **PatientOut.build(patient, today=_today()).model_dump(),
        consents=[ConsentOut.build(consent) for consent in consents],
        phone_bindings=[PhoneBindingOut.build(binding) for binding in bindings],
        appointments=[AppointmentOut.build(view) for view in appointments],
    )


class ContactIn(BaseModel):
    #: The pending case the contact is for. An administrator may ask without one.
    escalation_id: uuid.UUID | None = None


CONTACT_REFUSED: Final = (
    "Los datos de contacto se muestran desde un caso pendiente de este paciente."
)


@router.post(
    "/patients/{patient_id}/contact",
    response_model=PatientContactOut,
    summary="One patient's document, phones and e-mail in full",
)
async def show_contact(
    session: SessionDep,
    user: UserDep,
    scope: ClinicScopeDep,
    patient_id: uuid.UUID,
    body: ContactIn,
) -> PatientContactOut:
    """So a member of staff can call or write to the patient of a pending case (ADR-13).

    One patient at a time, and a POST because it is something a person did: the entry in the
    audit log says who, which fields and for which case. Reception needs a case of this patient
    that is still open; without one the attempt is refused, and recorded too.
    """
    allowed = (
        user.is_admin
        if body.escalation_id is None
        else await scheduling.is_open_case_of(
            session,
            clinic_id=scope.clinic_id,
            escalation_id=body.escalation_id,
            patient_id=patient_id,
        )
    )
    if not allowed:
        await refuse(
            session,
            status.HTTP_403_FORBIDDEN,
            CONTACT_REFUSED,
            action=AccessAction.DISCLOSE,
            access=Access(resource="patients", resource_id=str(patient_id), patient_id=patient_id),
        )
    patient = require_found(
        await registry.disclose_patient(
            session,
            clinic_id=scope.clinic_id,
            patient_id=patient_id,
            fields=PatientContactOut.IDENTIFIERS,
            case_id=body.escalation_id,
        ),
        "Patient",
    )
    return PatientContactOut.build(patient)


def _blank_is_null(value: object) -> object:
    return (value.strip() or None) if isinstance(value, str) else value


#: A box of a form: spaces around it do not count, and one left empty clears the field.
type Box[T] = Annotated[T | None, BeforeValidator(_blank_is_null)]

PHONE_NEEDED: Final = "El teléfono del paciente no se puede borrar: escriba el número nuevo."


class PatientIn(BaseModel):
    """A correction. Only the fields sent change; null or blank clears one."""

    model_config = ConfigDict(extra="forbid")

    phone: Box[Annotated[str, Field(max_length=40)]] = None
    email: Box[Annotated[str, Field(max_length=254, pattern=EMAIL_SHAPE)]] = None
    secondary_contact_name: Box[Annotated[str, Field(max_length=200)]] = None
    secondary_contact_phone: Box[Annotated[str, Field(max_length=40)]] = None
    municipality_divipola: Box[Annotated[str, Field(pattern=r"^[0-9]{5}$")]] = None
    neighborhood: Box[Annotated[str, Field(max_length=120)]] = None


@router.patch(
    "/patients/{patient_id}",
    response_model=PatientOut,
    summary="Correct a patient's contact data or address",
)
async def correct_patient(
    session: SessionDep, scope: ClinicScopeDep, patient_id: uuid.UUID, body: PatientIn
) -> PatientOut:
    """The phone is also how the agent recognises who writes, so a new one replaces the old:
    whoever has the old number now no longer reaches this patient's appointments."""
    values = body.model_dump(exclude_unset=True)
    if "phone" in values:
        values["phone_e164"] = values.pop("phone")
        if values["phone_e164"] is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, PHONE_NEEDED)
    for field in ("phone_e164", "secondary_contact_phone"):
        if values.get(field):
            values[field] = canonical_phone(values[field])

    patient = require_found(
        await registry.lock_patient(session, clinic_id=scope.clinic_id, patient_id=patient_id),
        "Patient",
    )
    if phone := values.get("phone_e164"):
        await identity.move_phone(
            session, patient=patient, phone_e164=phone, now=datetime.now(BOGOTA)
        )
    await registry.update_patient(session, patient, values)
    return PatientOut.build(patient, today=_today())


HAS_APPOINTMENT: Final = (
    "El paciente tiene una cita vigente. Cancélela primero y vuelva a intentarlo."
)
HAS_SURGERY: Final = (
    "El paciente tiene una cirugía programada. Cancélela primero y vuelva a intentarlo."
)


@router.delete(
    "/patients/{patient_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a patient, saying why, and their scanned records if asked (administrator)",
    responses={409: {"description": "They still have an appointment or a surgery ahead."}},
)
async def delete_patient(
    session: SessionDep,
    scope: ClinicScopeDep,
    _: AdminDep,
    patient_id: uuid.UUID,
    reason: PatientDeletionReason,
    erase_scans: Annotated[
        bool, Query(description="Also erase the scanned records linked to them. Not reversible.")
    ],
) -> None:
    """The patient disappears from every screen, search and export, the agent no longer
    recognises them, and nothing more is sent. Their encrypted record and past appointments stay.

    The scans are asked about because a clinical record has a legal retention period: kept, they
    are out of sight but still stored. The time they had reserved is checked after the deletion
    is written: its audit entry waits for any booking being saved, and one that comes later no
    longer finds the patient. A refusal undoes everything.
    """
    now = datetime.now(BOGOTA)
    clinic_id = scope.clinic_id
    patient = require_found(
        await registry.lock_patient(session, clinic_id=clinic_id, patient_id=patient_id),
        "Patient",
    )
    await registry.delete_patient(
        session, patient, reason=reason, scans_erased=erase_scans, now=now
    )
    if await scheduling.has_time_reserved(session, clinic_id=clinic_id, patient_id=patient_id):
        raise HTTPException(status.HTTP_409_CONFLICT, HAS_APPOINTMENT)
    if await surgical.has_time_reserved(session, clinic_id=clinic_id, patient_id=patient_id):
        raise HTTPException(status.HTTP_409_CONFLICT, HAS_SURGERY)

    await surgeries.cancel_requests_of(session, clinic_id=clinic_id, patient_id=patient_id)
    await wellness.cancel_for_patient(session, clinic_id=clinic_id, patient_id=patient_id)
    await identity.withdraw_consents(
        session, clinic_id=clinic_id, patient_id=patient_id, purpose=None, now=now
    )
    await identity.revoke_phones(session, clinic_id=clinic_id, patient_id=patient_id, now=now)
    if erase_scans:
        await documents.delete_for_patient(
            session, clinic_id=clinic_id, patient_id=patient_id, reason=reason
        )


class ConsentIn(BaseModel):
    """An authorization the patient has just given."""

    purpose: ConsentPurpose
    channel: ConsentChannel
    #: Not `imported_declaration`: that is what a file claims, not what a person witnessed.
    evidence_kind: Literal[
        EvidenceKind.WRITTEN, EvidenceKind.VERBAL_RECORDED, EvidenceKind.DIGITAL_FORM
    ]
    #: Where the evidence is kept: a folder and page, a recording, a form number.
    evidence_ref: Box[Annotated[str, Field(max_length=500)]] = None
    #: Which version of the clinic's data-processing policy they agreed to.
    policy_version: Annotated[str, Field(min_length=1, max_length=40, pattern=r"\S")]


class WithdrawIn(BaseModel):
    purpose: ConsentPurpose


@router.post(
    "/patients/{patient_id}/consents",
    response_model=ConsentOut,
    status_code=status.HTTP_201_CREATED,
    summary="Record an authorization the patient gave",
)
async def record_consent(
    session: SessionDep, scope: ClinicScopeDep, patient_id: uuid.UUID, body: ConsentIn
) -> ConsentOut:
    patient = require_found(
        await registry.lock_patient(session, clinic_id=scope.clinic_id, patient_id=patient_id),
        "Patient",
    )
    consent = await identity.record_consent(
        session, patient=patient, now=datetime.now(BOGOTA), **body.model_dump()
    )
    return ConsentOut.build(consent)


@router.post(
    "/patients/{patient_id}/consents/withdraw",
    response_model=list[ConsentOut],
    summary="Withdraw every live authorization for one purpose",
)
async def withdraw_consent(
    session: SessionDep, scope: ClinicScopeDep, patient_id: uuid.UUID, body: WithdrawIn
) -> list[ConsentOut]:
    """The patient's right to revoke (Ley 1581, article 8). The rows stay, dated: they are the
    record that the patient agreed once. 404 when there was nothing to withdraw."""
    withdrawn = await identity.withdraw_consents(
        session,
        clinic_id=scope.clinic_id,
        patient_id=patient_id,
        purpose=body.purpose,
        now=datetime.now(BOGOTA),
    )
    require_found(withdrawn or None, "live consent")
    return [ConsentOut.build(consent) for consent in withdrawn]


@router.get("/appointments", response_model=Page[AppointmentOut])
async def list_appointments(
    session: SessionDep,
    scope: ClinicScopeDep,
    page: PageDep,
    doctor_id: uuid.UUID | None = None,
    patient_id: uuid.UUID | None = None,
    status_filter: Annotated[AppointmentStatus | None, Query(alias="status")] = None,
    date_from: Annotated[
        Day | None, Query(description="First Bogotá calendar day to include")
    ] = None,
    date_to: Annotated[Day | None, Query(description="Last Bogotá calendar day to include")] = None,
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


@router.get(
    "/appointments/{appointment_id}/history",
    response_model=list[HistoryOut],
    summary="Everything that happened to one appointment, oldest first",
)
async def appointment_history(
    session: SessionDep, scope: ClinicScopeDep, appointment_id: uuid.UUID
) -> list[HistoryOut]:
    """Moving an appointment makes another one; this covers all of them, whichever is asked
    about."""
    history = require_found(
        await scheduling.appointment_history(
            session, clinic_id=scope.clinic_id, appointment_id=appointment_id
        ),
        "Appointment",
    )
    return [
        HistoryOut.build(
            entry,
            appointment_id=entry.event.appointment_id,
            start=entry.start.astimezone(BOGOTA),
        )
        for entry in history
    ]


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
