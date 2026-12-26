"""Response models for the dashboard's API.

Appointment `start` and `end` are converted to Bogotá time (-05:00). Other
timestamps are serialized with whatever UTC offset the database session
returns them in; all of them are absolute instants.

Document numbers, phone numbers and emails are masked (see masking.py).
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, time
from typing import Any, ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict

from src.api.review.masking import mask_email, mask_tail
from src.audit.models import AccessLogEntry
from src.audit.service import ChainVerification
from src.core.colombian_ids import age_on
from src.core.pagination import PageResult
from src.core.timezones import BOGOTA
from src.identity.models import Consent, PhoneBinding
from src.identity.repository import SharedHandset
from src.registry.models import Clinic, Doctor, Location, Patient
from src.scheduling.availability import Slot
from src.scheduling.models import (
    AppointmentType,
    AvailabilityException,
    AvailabilityRule,
    EscalationReason,
)
from src.scheduling.repository import AppointmentView, Change, EscalationView

WEEKDAY_NAMES_ES = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page[T](BaseModel):
    items: list[T]
    total: int
    limit: int
    offset: int


def to_page[S, T](result: PageResult[S], items: list[T]) -> Page[T]:
    return Page[T](items=items, total=result.total, limit=result.limit, offset=result.offset)


class Summary(BaseModel):
    clinic_id: uuid.UUID
    app_env: str
    real_patient_data_allowed: bool
    row_counts: dict[str, int]
    appointments_by_status: dict[str, int]
    #: For the menu's counter, on every page: a number, so it reads nobody's case.
    open_cases: int
    #: Clinic settings a patient message needs and the clinic has not set. Without the public
    #: phone every first message and reminder is refused by the gate, so the dashboard says so.
    missing_setup: list[str] = []


class ClinicOut(_Out):
    id: uuid.UUID
    name: str
    timezone: str
    locale: str
    created_at: datetime

    @classmethod
    def build(cls, clinic: Clinic) -> ClinicOut:
        return cls.model_validate(clinic)


class LocationOut(_Out):
    id: uuid.UUID
    clinic_id: uuid.UUID
    name: str
    address: str

    @classmethod
    def build(cls, location: Location) -> LocationOut:
        return cls.model_validate(location)


class AppointmentTypeOut(_Out):
    id: uuid.UUID
    clinic_id: uuid.UUID
    name: str
    duration_minutes: int
    buffer_minutes: int
    sensitivity: str

    @classmethod
    def build(cls, appointment_type: AppointmentType) -> AppointmentTypeOut:
        return cls.model_validate(appointment_type)


class AvailabilityRuleOut(_Out):
    id: uuid.UUID
    location_id: uuid.UUID
    weekday: int
    weekday_name: str
    start_time: time
    end_time: time
    valid_from: date
    valid_until: date | None

    @classmethod
    def build(cls, rule: AvailabilityRule) -> AvailabilityRuleOut:
        return cls(
            id=rule.id,
            location_id=rule.location_id,
            weekday=rule.weekday,
            weekday_name=WEEKDAY_NAMES_ES[rule.weekday],
            start_time=rule.start_time,
            end_time=rule.end_time,
            valid_from=rule.valid_from,
            valid_until=rule.valid_until,
        )


class AvailabilityExceptionOut(_Out):
    id: uuid.UUID
    on_date: date
    kind: str
    start_time: time | None
    end_time: time | None

    @classmethod
    def build(cls, exception: AvailabilityException) -> AvailabilityExceptionOut:
        return cls.model_validate(exception)


class DoctorOut(_Out):
    id: uuid.UUID
    clinic_id: uuid.UUID
    full_name: str
    specialty: str
    active: bool
    #: How staff reach the doctor. Returned in full to staff: the masking on the
    #: patient screens protects patients from the people browsing them, and a
    #: colleague's phone number is what this screen is for. Encrypted at rest
    #: regardless (migration 0010).
    phone: str | None = None
    secondary_phone: str | None = None
    email: str | None = None

    @classmethod
    def build(cls, doctor: Doctor) -> DoctorOut:
        return cls.model_validate(doctor)


class DoctorDetail(DoctorOut):
    availability_rules: list[AvailabilityRuleOut]
    availability_exceptions: list[AvailabilityExceptionOut]
    upcoming_active_appointments: int


class PatientOut(BaseModel):
    id: uuid.UUID
    clinic_id: uuid.UUID
    document_type: str
    document_number_masked: str | None
    given_names: str
    family_names: str
    birth_date: date | None
    age: int | None
    is_minor: bool | None
    phone_masked: str | None
    email_masked: str | None
    #: The patient's health insurer as the clinic wrote it ("Sanitas", "Sura").
    #: Not an identifier, so never masked.
    eps: str | None
    #: Who to try when the patient does not answer: a child, a spouse, a friend.
    #: The importer has carried both fields since migration 0005; the API simply
    #: never returned them, so the screen could not show what the import held.
    secondary_contact_name: str | None
    secondary_contact_phone_masked: str | None
    #: The five-digit DANE code and the neighbourhood in the clinic's own words, for the report
    #: of missed appointments by zone.
    municipality_divipola: str | None
    neighborhood: str | None
    created_at: datetime

    @classmethod
    def build(cls, patient: Patient, *, today: date) -> PatientOut:
        """A patient with their identifiers masked, for every role (ADR-13)."""
        age = _age_on(patient.birth_date, today)
        return cls(
            id=patient.id,
            clinic_id=patient.clinic_id,
            document_type=patient.document_type,
            document_number_masked=mask_tail(patient.document_number),
            given_names=patient.given_names,
            family_names=patient.family_names,
            birth_date=patient.birth_date,
            age=age,
            is_minor=None if age is None else age < 18,
            phone_masked=mask_tail(patient.phone_e164),
            email_masked=mask_email(patient.email),
            eps=patient.eps,
            secondary_contact_name=patient.secondary_contact_name,
            secondary_contact_phone_masked=mask_tail(patient.secondary_contact_phone),
            municipality_divipola=patient.municipality_divipola,
            neighborhood=patient.neighborhood,
            created_at=patient.created_at,
        )


class ConsentOut(BaseModel):
    id: uuid.UUID
    patient_id: uuid.UUID
    purpose: str
    channel: str
    granted_at: datetime
    revoked_at: datetime | None
    active: bool
    evidence_kind: str
    #: Where the evidence is kept, as whoever recorded it wrote it.
    evidence_ref: str | None
    policy_version: str

    @classmethod
    def build(cls, consent: Consent) -> ConsentOut:
        return cls(
            id=consent.id,
            patient_id=consent.patient_id,
            purpose=consent.purpose,
            channel=consent.channel,
            granted_at=consent.granted_at,
            revoked_at=consent.revoked_at,
            active=consent.revoked_at is None,
            evidence_kind=consent.evidence_kind,
            evidence_ref=consent.evidence_ref,
            policy_version=consent.policy_version,
        )


class PhoneBindingOut(_Out):
    id: uuid.UUID
    patient_id: uuid.UUID
    relationship_kind: str
    verified_at: datetime | None
    revoked_at: datetime | None

    @classmethod
    def build(cls, binding: PhoneBinding) -> PhoneBindingOut:
        return cls.model_validate(binding)


class PatientContactOut(BaseModel):
    """What staff need to reach one patient, in full. Every other answer masks these."""

    #: The fields the audit entry names. A document's type on its own identifies nobody.
    IDENTIFIERS: ClassVar[tuple[str, ...]] = (
        "document_number",
        "phone_e164",
        "email",
        "secondary_contact_name",
        "secondary_contact_phone",
    )

    document_type: str
    document_number: str
    phone_e164: str | None
    email: str | None
    secondary_contact_name: str | None
    secondary_contact_phone: str | None

    @classmethod
    def build(cls, patient: Patient) -> PatientContactOut:
        return cls(
            document_type=patient.document_type,
            **{field: getattr(patient, field) for field in cls.IDENTIFIERS},
        )


class ChangeOut(BaseModel):
    """What happened to an appointment, who did it, when and through which channel."""

    at: datetime
    #: offered, booked, confirmed, rescheduled, cancelled, checked_in, started, completed or
    #: no_show.
    kind: str
    #: patient, staff or system.
    actor: str
    #: The member of staff. Null for the other two, and for what staff did before accounts.
    actor_name: str | None
    channel: str | None
    #: Why, as it was written; for `offered`, how many dates.
    reason: str | None
    cancelled_by: str | None

    @classmethod
    def build(cls, change: Change, **more: Any) -> Self:
        event = change.event
        return cls(
            at=event.occurred_at.astimezone(BOGOTA),
            kind=event.kind,
            actor=event.actor,
            actor_name=change.actor_name,
            channel=event.channel,
            reason=event.reason,
            cancelled_by=event.cancelled_by,
            **more,
        )


class HistoryOut(ChangeOut):
    #: Moving an appointment makes another one: which of them this happened to, and when that
    #: one was for.
    appointment_id: uuid.UUID
    start: datetime


class AppointmentOut(BaseModel):
    id: uuid.UUID
    clinic_id: uuid.UUID
    status: str
    start: datetime
    end: datetime
    duration_minutes: int
    expires_at: datetime | None
    doctor_id: uuid.UUID
    doctor_name: str
    specialty: str
    patient_id: uuid.UUID
    patient_name: str
    location_id: uuid.UUID
    location_name: str
    appointment_type: str
    #: The newest thing that happened to it. Null when it is as the clinic's file brought it.
    last_change: ChangeOut | None

    @classmethod
    def build(cls, view: AppointmentView) -> AppointmentOut:
        appointment = view.appointment
        if appointment.during.lower is None or appointment.during.upper is None:
            # Unreachable for stored rows: a CHECK constraint requires both bounds.
            raise ValueError(f"Appointment {appointment.id} has an unbounded time range")
        start = appointment.during.lower.astimezone(BOGOTA)
        end = appointment.during.upper.astimezone(BOGOTA)
        return cls(
            id=appointment.id,
            clinic_id=appointment.clinic_id,
            status=appointment.status,
            start=start,
            end=end,
            duration_minutes=int((end - start).total_seconds() // 60),
            expires_at=appointment.expires_at,
            doctor_id=appointment.doctor_id,
            doctor_name=view.doctor_name,
            specialty=view.specialty,
            patient_id=appointment.patient_id,
            patient_name=f"{view.patient_given_names} {view.patient_family_names}",
            location_id=appointment.location_id,
            location_name=view.location_name,
            appointment_type=view.appointment_type_name,
            last_change=ChangeOut.build(view.last_change) if view.last_change else None,
        )


class PatientDetail(PatientOut):
    consents: list[ConsentOut]
    phone_bindings: list[PhoneBindingOut]
    appointments: list[AppointmentOut]


class HandsetMemberOut(BaseModel):
    patient_id: uuid.UUID
    patient_name: str
    relationship_kind: str


class SharedHandsetOut(BaseModel):
    reference: str
    patient_count: int
    members: list[HandsetMemberOut]

    @classmethod
    def build(cls, handset: SharedHandset) -> SharedHandsetOut:
        return cls(
            reference=handset.reference,
            patient_count=len(handset.members),
            members=[
                HandsetMemberOut(
                    patient_id=member.binding.patient_id,
                    patient_name=f"{member.given_names} {member.family_names}",
                    relationship_kind=member.binding.relationship_kind,
                )
                for member in handset.members
            ],
        )


class AuditEntryOut(BaseModel):
    id: int
    occurred_at: datetime
    actor_kind: str
    actor_id: str | None
    #: Who the account belongs to, when the actor is a member of staff.
    actor_name: str | None
    patient_id: uuid.UUID | None
    #: Null when the entry names no patient, or one deleted since.
    patient_name: str | None
    patient_document_masked: str | None
    action: str
    resource: str
    resource_id: str | None
    purpose: str
    channel: str | None
    request_id: str | None
    processor: str | None
    processor_model: str | None
    fields_disclosed: list[str] | None
    zero_retention: bool | None
    #: `denied` for an attempt that was refused, otherwise null: it was done.
    outcome: str | None
    detail: dict[str, Any] | None
    row_hash_prefix: str

    @classmethod
    def build(
        cls, entry: AccessLogEntry, *, actors: dict[str, str], patients: dict[uuid.UUID, Patient]
    ) -> AuditEntryOut:
        patient = patients.get(entry.patient_id) if entry.patient_id else None
        return cls(
            id=entry.id,
            occurred_at=entry.occurred_at,
            actor_kind=entry.actor_kind,
            actor_id=entry.actor_id,
            actor_name=actors.get(entry.actor_id or ""),
            patient_id=entry.patient_id,
            patient_name=(
                f"{patient.given_names} {patient.family_names}".strip() if patient else None
            ),
            patient_document_masked=mask_tail(patient.document_number) if patient else None,
            action=entry.action,
            resource=entry.resource,
            resource_id=entry.resource_id,
            purpose=entry.purpose,
            channel=entry.channel,
            request_id=entry.request_id,
            processor=entry.processor,
            processor_model=entry.processor_model,
            fields_disclosed=entry.fields_disclosed,
            zero_retention=entry.zero_retention,
            outcome=entry.outcome,
            detail=entry.detail,
            row_hash_prefix=entry.row_hash[:8].hex(),
        )


class ChainVerificationOut(BaseModel):
    rows_checked: int
    intact: bool
    first_broken_id: int | None
    truncated_after_id: int | None
    #: The oldest entry an external anchor witnessed that the log no longer holds as it was:
    #: the whole log was rewritten.
    rewritten_at_id: int | None
    #: The newest entry an external anchor witnessed, when the log ends before it.
    ends_before_id: int | None
    #: External anchors compared. Zero: nothing outside the database vouches for the log.
    external_anchors: int

    @classmethod
    def build(cls, verification: ChainVerification) -> ChainVerificationOut:
        return cls(
            rows_checked=verification.rows_checked,
            intact=verification.intact,
            first_broken_id=verification.first_broken_id,
            truncated_after_id=verification.truncated_after_id,
            rewritten_at_id=verification.rewritten_at_id,
            ends_before_id=verification.ends_before_id,
            external_anchors=verification.external_anchors,
        )


def _age_on(birth_date: date | None, today: date) -> int | None:
    return None if birth_date is None else age_on(birth_date, today)


class SlotOut(BaseModel):
    """One bookable slot, computed rather than stored.

    Derived from the doctor's rules, their dated exceptions, Colombian public
    holidays and whatever already occupies their diary -- recomputed on every
    request, so it cannot drift from reality the way a stored slot table does.
    """

    start: datetime
    end: datetime
    duration_minutes: int

    @classmethod
    def build(cls, slot: Slot) -> SlotOut:
        start = slot.start.astimezone(BOGOTA)
        end = slot.end.astimezone(BOGOTA)
        return cls(
            start=start,
            end=end,
            duration_minutes=int((end - start).total_seconds() // 60),
        )


class CaseAppointmentOut(BaseModel):
    """The appointment a case is about, as it stands now: one cancelled since says so."""

    id: uuid.UUID
    start: datetime
    end: datetime
    status: str
    doctor_name: str
    location_name: str
    appointment_type: str

    @classmethod
    def build(cls, view: EscalationView) -> CaseAppointmentOut | None:
        appointment = view.appointment
        if appointment is None:
            return None
        start, end = appointment.during.lower, appointment.during.upper
        return cls.model_validate(
            {
                "id": appointment.id,
                "start": start and start.astimezone(BOGOTA),
                "end": end and end.astimezone(BOGOTA),
                "status": appointment.status,
                "doctor_name": view.doctor_name,
                "location_name": view.location_name,
                "appointment_type": view.appointment_type_name,
            }
        )


CaseOrigin = Literal["agent", "daily_check", "patient"]

#: Who put a case in the queue, by its reason. The conversation agent opens all the others.
_CASE_ORIGINS: Final[dict[str, CaseOrigin]] = {
    EscalationReason.ATTENDANCE_UNRECORDED: "daily_check",
    EscalationReason.PATIENT_ASKED_FOR_A_HUMAN: "patient",
}


class EscalationOut(BaseModel):
    """One thing a human has to deal with, and how it ended.

    `detail_es` is the Spanish sentence a receptionist reads and acts on; the
    reason code is what the queue is sorted and filtered by. The patient's name
    is shown in full, as on every other screen, and their document, phone and
    email are masked: `POST /patients/{id}/contact` shows those for an open case.
    """

    id: uuid.UUID
    clinic_id: uuid.UUID
    reason: str
    origin: CaseOrigin
    status: str
    detail_es: str
    context: dict[str, Any]
    #: What the patient answered to a wellness check-in. Null on every other case.
    patient_reply: str | None
    created_at: datetime
    resolved_at: datetime | None
    #: What was done about it and by whom. Null on a case closed before accounts existed.
    resolution_note: str | None
    resolved_by_name: str | None
    patient_id: uuid.UUID | None
    #: None when the escalation names no patient, which is itself a reason to
    #: escalate: somebody messaged the clinic and nobody knows who.
    patient_name: str | None
    patient_document_masked: str | None
    patient_phone_masked: str | None
    patient_email_masked: str | None
    appointment_id: uuid.UUID | None
    appointment: CaseAppointmentOut | None

    @classmethod
    def build(cls, view: EscalationView) -> EscalationOut:
        row, patient = view.escalation, view.patient
        return cls(
            id=row.id,
            clinic_id=row.clinic_id,
            reason=str(row.reason),
            origin=_CASE_ORIGINS.get(row.reason, "agent"),
            status=str(row.status),
            detail_es=row.detail_es,
            context=dict(row.context or {}),
            patient_reply=row.patient_reply,
            created_at=row.created_at,
            resolved_at=row.resolved_at,
            resolution_note=row.resolution_note,
            resolved_by_name=view.resolved_by_name,
            patient_id=row.patient_id,
            patient_name=(
                f"{patient.given_names} {patient.family_names}".strip() if patient else None
            ),
            patient_document_masked=mask_tail(patient.document_number) if patient else None,
            patient_phone_masked=mask_tail(patient.phone_e164) if patient else None,
            patient_email_masked=mask_email(patient.email) if patient else None,
            appointment_id=row.appointment_id,
            appointment=CaseAppointmentOut.build(view),
        )
