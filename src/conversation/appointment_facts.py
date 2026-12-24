"""The verified facts about an appointment's clinic, site and doctor, built from their records.

One place for them, because two callers need exactly the same values: the conversation graph,
which states them in a reply, and the reminder dispatcher, which states them in a message the
clinic starts. Two copies would drift, and a reminder that names a different doctor than the
confirmation would is the kind of difference nobody notices until a patient does.

Everything here reads a record and returns a plain value or a `FactsBuilder`; nothing writes,
and nothing takes patient text (rule 3).
"""

from __future__ import annotations

import uuid
from typing import Any, Final

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.conversation.facts import FactsBuilder
from src.conversation.validator import check_clinic_text
from src.core.logging import get_logger
from src.registry.models import Clinic, Doctor, Location

log = get_logger(__name__)

#: Where a clinic's public contact number lives. `clinics.settings` is a JSONB
#: column that existed unused until now, which is the right home for a value
#: the schema has no dedicated field for: a migration adding `clinics.phone`
#: belongs to M4, where the channel layer needs it for real, rather than being
#: slipped into M3 as a side effect of writing a template.
CLINIC_PHONE_SETTING: Final = "public_phone_e164"

#: How early a patient is asked to arrive. A clinic policy rather than a
#: clinical instruction, which is why a template may state it at all — but it
#: is a number the clinic should own, so it reads from settings with this as
#: the fallback.
ARRIVE_MINUTES_SETTING: Final = "arrive_minutes_early"
DEFAULT_ARRIVE_MINUTES: Final = 30

#: The clinic's own sentence ending a confirmation: `clinics.settings["confirmation_note"]`.
CONFIRMATION_NOTE_SETTING: Final = "confirmation_note"

#: What a clinic that has not written its own note tells its patients.
DEFAULT_CONFIRMATION_NOTE: Final = "Si tiene exámenes o imágenes previas, tráigalos."

#: A note longer than this is cut: it is one sentence in a message, not a page.
MAX_CONFIRMATION_NOTE_CHARS: Final = 200


def confirmation_note(config: dict[str, Any]) -> tuple[str | None, tuple[str, ...]]:
    """The sentence a clinic ends its confirmations with, and why it was dropped.

    Tidied first: whitespace and line breaks become single spaces, and it ends
    as a sentence. A note with no letter or digit in it ("." or "-") says
    nothing and is no note. Rule 5 covers what a clinic configures as much as what a
    model writes, so a note with medical advice or clinical preparation in it
    (`check_clinic_text`) is dropped here, once, and the confirmation goes out
    without it instead of every confirmation for the clinic being refused at
    the gate and handed to staff. The second value names what was refused, for
    the log; it is empty when the note is used or was never configured.
    """
    note = config.get(CONFIRMATION_NOTE_SETTING, DEFAULT_CONFIRMATION_NOTE)
    if not isinstance(note, str):
        return None, ()
    note = " ".join(note.split())[:MAX_CONFIRMATION_NOTE_CHARS].rstrip(" :;,")
    if not any(character.isalnum() for character in note):
        return None, ()
    if note[-1] not in ".!?":
        note += "."
    refused = check_clinic_text(note)
    if refused:
        return None, tuple(dict.fromkeys(finding.detail for finding in refused))
    return note, ()


async def location_facts(
    session: AsyncSession, *, clinic_id: uuid.UUID, location_id: uuid.UUID
) -> dict[str, str | None]:
    """The site's name and address, from its own record."""
    site = (
        await session.execute(
            select(Location).where(Location.clinic_id == clinic_id, Location.id == location_id)
        )
    ).scalar_one_or_none()
    if site is None:
        return {}
    address = " ".join((site.address or "").split())
    return {"location_name": site.name, "location_address": address or None}


async def doctor_facts(
    session: AsyncSession, *, clinic_id: uuid.UUID, doctor_id: uuid.UUID
) -> dict[str, str | None]:
    """The doctor's name and specialty, for the templates that state them.

    Resolved here rather than returned by a tool: a tool reports what it *did*,
    and no tool changes a doctor. Without this the confirmation template cannot
    render — which is how it failed the first time the graph met a real
    database, exhausting the gate on a draft that was never going to pass.
    """
    doctor = (
        await session.execute(
            select(Doctor).where(Doctor.clinic_id == clinic_id, Doctor.id == doctor_id)
        )
    ).scalar_one_or_none()
    if doctor is None:
        return {}
    return {"doctor_name": doctor.full_name, "specialty": doctor.specialty}


async def clinic_facts(
    session: AsyncSession, *, clinic_id: uuid.UUID
) -> tuple[FactsBuilder, dict[str, Any]]:
    """The clinic's own details, which several templates need, and its settings.

    A clinic with no configured phone number yields no `clinic_phone` fact, and the templates
    that need one then raise `MissingFact` rather than sending "llame al \ufffd". That is the
    correct failure: a cancellation telling a patient to call a number that is not there is
    worse than an escalation telling staff to call the patient.
    """
    builder = FactsBuilder()
    clinic = (
        await session.execute(select(Clinic).where(Clinic.id == clinic_id))
    ).scalar_one_or_none()
    config: dict[str, Any] = {}
    if clinic is not None:
        config = dict(clinic.settings or {})
        phone = config.get(CLINIC_PHONE_SETTING)
        note, refused = confirmation_note(config)
        if refused:
            # What was refused, never the note: it is the clinic's to fix, and the log is where
            # it can find out why its confirmations changed.
            log.warning("clinic_note_dropped", clinic_id=str(clinic.id), refused=refused)
        builder.set(
            clinic_name=clinic.name,
            clinic_phone=str(phone) if phone else None,
            arrive_minutes_early=int(config.get(ARRIVE_MINUTES_SETTING, DEFAULT_ARRIVE_MINUTES)),
            clinic_note=note,
        )
    return builder, config
