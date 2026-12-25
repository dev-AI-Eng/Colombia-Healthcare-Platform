"""Synthetic Colombian clinic data for development and review (ADR-11).

Everything generated here is fictional. Names and emails come from Faker's
`es_CO` locale; document and phone numbers come from a `random.Random`. Both use
a fixed seed, so these values repeat for the same parameters. Birth dates are
relative to the current date, and availability and appointment dates to the
`today` argument (the current Bogotá date by default).

Generated data:
* one clinic with one location and one 20-minute appointment type;
* doctors cycling through eight specialties, each available Monday to Friday
  08:00-12:00 and 14:00-17:00 (a morning and an afternoon, so an offer of dates
  can show times across the day);
* patients, each with a phone binding to their own number and an
  appointment-messaging consent;
* one handset shared by the first three patients, bound as `caregiver`, to
  exercise the shared-phone case (ADR-18);
* twelve consecutive 20-minute appointments per doctor, starting at 08:00
  Bogotá time on the next working day after the seeding date, each assigned to a
  randomly chosen patient.

Every created patient, binding, consent and appointment is recorded in the
audit log as a `create` access.

Run through `python main.py` (automatic when the database is empty) or directly:

    python -m src.devdata.seed [--patients 200] [--doctors 8]
"""

from __future__ import annotations

import argparse
import asyncio
import random
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Final

from faker import Faker
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import Range
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction, ActorKind, AuditContext, audit_context
from src.audit.service import Access, record_accesses
from src.core.colombian_ids import MAJORITY_AGE, TI_MIN_AGE, age_on
from src.core.config import get_settings
from src.core.crypto import blind_index
from src.core.db import configure_event_loop_policy, dispose_engine, get_sessionmaker
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.identity.models import (
    BindingRelationship,
    Consent,
    ConsentChannel,
    ConsentPurpose,
    EvidenceKind,
    PhoneBinding,
)
from src.knowledge.models import ClinicProtocol, ProtocolTopic
from src.registry.models import Clinic, Doctor, DocumentType, Location, Patient
from src.scheduling.availability import colombian_holidays
from src.scheduling.models import (
    COMMON_APPOINTMENT_TYPES,
    Appointment,
    AppointmentStatus,
    AppointmentType,
    AvailabilityRule,
)

RANDOM_SEED = 20260917
POLICY_VERSION = "synthetic-v1"
SPECIALTIES = (
    "Medicina General",
    "Pediatría",
    "Ginecología",
    "Ortopedia",
    "Dermatología",
    "Cardiología",
    "Oftalmología",
    "Urología",
)
# Weighted toward the cédula de ciudadanía, the most common adult document.
DOCUMENT_TYPES: tuple[DocumentType, ...] = (
    DocumentType.CC,
    DocumentType.TI,
    DocumentType.CE,
    DocumentType.PT,
    DocumentType.RC,
)
DOCUMENT_TYPE_WEIGHTS: tuple[int, ...] = (70, 12, 8, 6, 4)

#: Foreign documents sit outside the age ladder, so a draw of one is kept as is.
FOREIGN_DOCUMENT_TYPES: frozenset[DocumentType] = frozenset({DocumentType.CE, DocumentType.PT})

#: Insurers as clinics write them. Free text in the schema, because the official
#: list changes and historical rows name defunct ones.
EPS_NAMES: tuple[str, ...] = (
    "Sanitas",
    "Sura",
    "Colsanitas",
    "Salud Total",
    "Nueva EPS",
    "Compensar",
    "Famisanar",
)


def _document_type_for_age(drawn: DocumentType, born: date, today: date) -> DocumentType:
    """The document a person of this age can actually hold.

    The weighted draw used to be the type outright, independent of the birth
    date beside it, so 36 of 200 seeded patients held a document their age rules
    out -- a cédula on a five-year-old, a tarjeta de identidad on a man of
    sixty. The client then asked for exactly that check on the import, and the
    demo data he would be shown broke it on a fifth of its rows.

    The draw is still made, so every other seeded value is unchanged; it only
    stops deciding the RC/TI/CC question, which age settles.
    """
    if drawn in FOREIGN_DOCUMENT_TYPES:
        return drawn
    age = age_on(born, today)
    if age < TI_MIN_AGE:
        return DocumentType.RC
    if age < MAJORITY_AGE:
        return DocumentType.TI
    return DocumentType.CC


APPOINTMENT_MINUTES = 20
#: A morning and an afternoon, with the lunch hour between them.
WORKING_BLOCKS = ((time(8, 0), time(12, 0)), (time(14, 0), time(17, 0)))
APPOINTMENTS_PER_DOCTOR = 12
SHARED_HANDSET_PATIENTS = 3


@dataclass(frozen=True, slots=True)
class SeedReport:
    clinic_id: uuid.UUID
    doctors: int
    patients: int
    appointments: int


#: Colombian mobile prefixes that actually exist, from libphonenumber's own
#: metadata (`is_valid_number` accepts these and rejects the rest of 3xx).
#:
#: The generator used to be "+573 then nine random digits", which produced
#: numbers like +573954336730 — possible-looking and invalid, because the 39x
#: and 33x ranges are not assigned. Nothing noticed until the patient-facing
#: cancel route began validating the number it was given: a seeded patient
#: could not prove who they were, because their own number was not real. The
#: same reasoning as CLAUDE.md §11 — libphonenumber's metadata tracks the 2021
#: renumbering and a hand-rolled rule does not — applies to generating a
#: number as much as to checking one.
#: 324 and 333 are deliberately absent although libphonenumber accepts them:
#: only part of each range is assigned, so random digits inside them produce an
#: invalid number a few percent of the time. Twenty-two fully-assigned prefixes
#: is ample variety for synthetic data, and modelling sub-ranges here would be
#: re-implementing the metadata this list exists to respect.
_MOBILE_PREFIXES: Final = (
    300, 301, 302, 303, 304, 305,
    310, 311, 312, 313, 314, 315, 316, 317, 318, 319,
    320, 321, 322, 323,
    350, 351,
)  # fmt: skip


def _colombian_mobile(rng: random.Random) -> str:
    """A valid Colombian mobile number in E.164.

    Valid, not merely well-shaped: `phonenumbers.is_valid_number` accepts every
    number this returns, which is what the import path and the patient-facing
    routes both require.
    """
    prefix = rng.choice(_MOBILE_PREFIXES)
    return f"+57{prefix}" + "".join(str(rng.randrange(10)) for _ in range(7))


def _next_working_day(today: date) -> date:
    day = today + timedelta(days=1)
    while day.weekday() >= 5 or day in colombian_holidays(day.year):
        day += timedelta(days=1)
    return day


def _secondary_contact(extra: random.Random, fake: Faker) -> dict[str, str | None]:
    """Who to try when the patient does not answer, for about six in ten.

    Not every record has one, which is the point of the column being optional.
    """
    if extra.random() > 0.6:
        return {"secondary_contact_name": None, "secondary_contact_phone": None}
    return {
        "secondary_contact_name": f"{fake.first_name()} {fake.last_name()}",
        "secondary_contact_phone": _colombian_mobile(extra),
    }


async def _create_patients(
    session: AsyncSession, clinic: Clinic, count: int, fake: Faker, rng: random.Random
) -> list[Patient]:
    patients: list[Patient] = []
    used_numbers: set[str] = set()
    today = datetime.now(BOGOTA).date()
    extra = random.Random(RANDOM_SEED + 1)
    for _ in range(count):
        document_number = str(rng.randrange(10_000_000, 2_000_000_000))
        while document_number in used_numbers:
            document_number = str(rng.randrange(10_000_000, 2_000_000_000))
        used_numbers.add(document_number)
        phone = _colombian_mobile(rng)
        drawn = rng.choices(DOCUMENT_TYPES, DOCUMENT_TYPE_WEIGHTS)[0]
        born = fake.date_of_birth(minimum_age=1, maximum_age=92)
        # A separate stream for the fields added later, so adding them did not
        # shift a single phone number or date the rest of the seed produces.
        patients.append(
            Patient(
                clinic_id=clinic.id,
                document_type=_document_type_for_age(drawn, born, today),
                document_number=document_number,
                document_number_bidx=blind_index(document_number),
                given_names=fake.first_name(),
                family_names=f"{fake.last_name()} {fake.last_name()}",
                birth_date=born,
                phone_e164=phone,
                phone_e164_bidx=blind_index(phone),
                email=fake.email(),
                eps=extra.choice(EPS_NAMES),
                **_secondary_contact(extra, fake),
            )
        )
    session.add_all(patients)
    await session.flush()
    return patients


async def seed_synthetic_data(
    session: AsyncSession, *, patients: int = 200, doctors: int = 8, today: date | None = None
) -> SeedReport | None:
    """Insert synthetic data into an empty database. Returns None if a clinic exists.

    `today` anchors availability and appointment dates; it defaults to the current
    Bogotá date. Must run inside a bound `AuditContext`. The caller commits.
    """
    if await session.scalar(select(Clinic.id).limit(1)) is not None:
        return None

    fake = Faker("es_CO")
    fake.seed_instance(RANDOM_SEED)
    rng = random.Random(RANDOM_SEED)
    now = datetime.now(BOGOTA)
    anchor = today or now.date()

    # Foreign keys have no ORM relationships, so parents are flushed before
    # children to give the unit of work a valid insert order.
    clinic = Clinic(
        name="Clínica Demo Bogotá",
        # The cancellation template tells a patient which number to call, and
        # a clinic without one cannot send it -- `render` refuses rather than
        # printing a placeholder. Seeded so the M3 demo works from a clean
        # install; the key is read by `conversation.graph`, and a dedicated
        # column arrives with M4's channel layer.
        settings={"public_phone_e164": "+57 601 555 0101"},
    )
    session.add(clinic)
    await session.flush()

    # Every table below is under row-level security. Without a scope the clinic
    # policies reject each insert, so the scope is bound before the first child
    # row and lasts for the rest of this transaction.
    await apply_clinic_scope(session, ClinicScope(clinic_id=clinic.id))

    # The clinic's confirmation protocol (M10): clinic-authored wording the agent
    # adds to its confirmations, drawn from the knowledge base and gated like any
    # other verified fact. Benign on purpose -- a note, never medical advice --
    # so the demo confirmation shows it instead of it being dropped.
    session.add(
        ClinicProtocol(
            clinic_id=clinic.id,
            topic=ProtocolTopic.CONFIRMATION,
            title="Nota de confirmación",
            content="Recuerde traer su documento de identidad el día de su cita.",
        )
    )

    location = Location(
        clinic_id=clinic.id, name="Sede Principal", address="Calle 100 # 15-20, Bogotá"
    )
    appointment_type = AppointmentType(
        clinic_id=clinic.id, name="Consulta general", duration_minutes=APPOINTMENT_MINUTES
    )
    doctor_rng = random.Random(RANDOM_SEED + 2)
    doctor_rows = [
        Doctor(
            clinic_id=clinic.id,
            full_name=f"Dr(a). {fake.first_name()} {fake.last_name()} {fake.last_name()}",
            specialty=SPECIALTIES[index % len(SPECIALTIES)],
            phone=_colombian_mobile(doctor_rng),
            # Not every doctor has a second number.
            secondary_phone=_colombian_mobile(doctor_rng) if index % 2 == 0 else None,
            email=fake.email(),
        )
        for index in range(doctors)
    ]
    session.add_all(
        [
            location,
            appointment_type,
            *(
                AppointmentType(clinic_id=clinic.id, name=name, duration_minutes=minutes)
                for name, minutes in COMMON_APPOINTMENT_TYPES
            ),
            *doctor_rows,
        ]
    )
    await session.flush()

    session.add_all(
        AvailabilityRule(
            clinic_id=clinic.id,
            doctor_id=doctor.id,
            location_id=location.id,
            weekday=weekday,
            start_time=start,
            end_time=end,
            valid_from=anchor,
        )
        for doctor in doctor_rows
        for weekday in range(5)
        for start, end in WORKING_BLOCKS
    )

    patient_rows = await _create_patients(session, clinic, patients, fake, rng)

    bindings = [
        PhoneBinding(
            clinic_id=clinic.id,
            phone_e164_bidx=patient.phone_e164_bidx,
            patient_id=patient.id,
            relationship_kind=BindingRelationship.SELF,
            verified_at=now,
        )
        for patient in patient_rows
        if patient.phone_e164_bidx is not None
    ]
    shared_number_index = blind_index(_colombian_mobile(rng))
    bindings += [
        PhoneBinding(
            clinic_id=clinic.id,
            phone_e164_bidx=shared_number_index,
            patient_id=patient.id,
            relationship_kind=BindingRelationship.CAREGIVER,
            verified_at=now,
        )
        for patient in patient_rows[:SHARED_HANDSET_PATIENTS]
    ]
    consents = [
        Consent(
            clinic_id=clinic.id,
            patient_id=patient.id,
            purpose=ConsentPurpose.APPOINTMENT_MESSAGING,
            channel=ConsentChannel.WHATSAPP,
            granted_at=now,
            evidence_kind=EvidenceKind.IMPORTED_DECLARATION,
            policy_version=POLICY_VERSION,
        )
        for patient in patient_rows
    ]

    first_start = datetime.combine(_next_working_day(anchor), time(8, 0), tzinfo=BOGOTA)
    appointments = [
        Appointment(
            clinic_id=clinic.id,
            patient_id=rng.choice(patient_rows).id,
            doctor_id=doctor.id,
            location_id=location.id,
            appointment_type_id=appointment_type.id,
            during=Range(start, start + timedelta(minutes=APPOINTMENT_MINUTES), bounds="[)"),
            status=AppointmentStatus.SCHEDULED,
        )
        for doctor in doctor_rows
        for start in (
            first_start + timedelta(minutes=APPOINTMENT_MINUTES * slot)
            for slot in range(APPOINTMENTS_PER_DOCTOR)
        )
    ]
    session.add_all([*bindings, *consents, *appointments])
    await session.flush()

    await record_accesses(
        session,
        AccessAction.CREATE,
        [Access(resource="patients", resource_id=str(p.id), patient_id=p.id) for p in patient_rows]
        + [
            Access(resource="phone_bindings", resource_id=str(b.id), patient_id=b.patient_id)
            for b in bindings
        ]
        + [
            Access(resource="consents", resource_id=str(c.id), patient_id=c.patient_id)
            for c in consents
        ]
        + [
            Access(resource="appointments", resource_id=str(a.id), patient_id=a.patient_id)
            for a in appointments
        ],
    )
    return SeedReport(
        clinic_id=clinic.id,
        doctors=len(doctor_rows),
        patients=len(patient_rows),
        appointments=len(appointments),
    )


async def run_seed(*, patients: int = 200, doctors: int = 8) -> SeedReport | None:
    """Seed in its own transaction as the runtime role.

    Allowed in any environment while ALLOW_REAL_PATIENT_DATA is false, and refused
    once it is true, so synthetic records never sit beside real ones.
    """
    settings = get_settings()
    if not settings.synthetic_seeding_allowed:
        raise RuntimeError(
            "Synthetic seeding is refused while ALLOW_REAL_PATIENT_DATA is true: "
            "synthetic records must never be mixed with real patient data."
        )
    context = AuditContext(actor_kind=ActorKind.SYSTEM, purpose="synthetic_seed", actor_id="seeder")
    try:
        with audit_context(context):
            async with get_sessionmaker()() as session, session.begin():
                return await seed_synthetic_data(session, patients=patients, doctors=doctors)
    finally:
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed synthetic clinic data into an empty database"
    )
    parser.add_argument("--patients", type=int, default=200)
    parser.add_argument("--doctors", type=int, default=8)
    args = parser.parse_args()
    configure_event_loop_policy()
    report = asyncio.run(run_seed(patients=args.patients, doctors=args.doctors))
    if report is None:
        print("Database already contains a clinic; nothing seeded.")
    else:
        print(
            f"Seeded {report.doctors} doctors, {report.patients} patients and "
            f"{report.appointments} appointments. All data is synthetic."
        )


if __name__ == "__main__":
    main()
