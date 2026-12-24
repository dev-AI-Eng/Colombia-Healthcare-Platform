"""Recording what happened to an appointment (ADR-14).

One function, called from inside the transaction that made the change. That is
the whole guarantee: `record_event` issues no commit, so the event and the
status change share a transaction and either both land or neither does. A
booking that commits without its event is impossible rather than unlikely.

**Why a separate table rather than reading status.** An appointment
rescheduled twice and then attended reads as `completed` today, and no report
built on current status can tell you it was ever rescheduled — which is
precisely the number a manager wants. Status answers "where is this now";
events answer "what happened", and only the second supports a funnel.

**Why the writer lives here and not in `booking.py`.** Two reasons. The
conversation graph and the staff routes both change appointments, and a
reporting table written in one of them would be missing the other's rows.
And a funnel whose completeness depends on remembering to add a line is a
funnel that is quietly wrong — so this is the only place that writes the
table, and `booking.py` calls it rather than reimplementing it.

**Actor is coarse on purpose.** `patient`, `staff` or `system`. A patient
cancelling and a receptionist cancelling are different facts about a clinic,
and a funnel that merges them hides the thing a manager is looking for. Which
member of staff is `actor_user_id`, taken from the request's audit context, so
no caller has to pass it and none can pass somebody else's.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Final

from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import ActorKind, get_context
from src.scheduling.models import (
    Appointment,
    AppointmentEvent,
    AppointmentEventKind,
    CancelledBy,
)

#: Who caused an event. A closed set, because a funnel grouped by free-form
#: text is a funnel nobody can read.
ACTOR_PATIENT: Final = "patient"
ACTOR_STAFF: Final = "staff"
ACTOR_SYSTEM: Final = "system"

VALID_ACTORS: Final[frozenset[str]] = frozenset({ACTOR_PATIENT, ACTOR_STAFF, ACTOR_SYSTEM})

#: Through which door it happened. Actor says who, channel says where: a patient
#: cancelling on WhatsApp and one phoning the front desk are different facts about
#: a clinic. `simulator` is the review screen that drives the real graph; it is
#: kept apart so a demo never counts as WhatsApp in a report.
CHANNEL_WHATSAPP: Final = "whatsapp"
CHANNEL_SMS: Final = "sms"
CHANNEL_EMAIL: Final = "email"
CHANNEL_STAFF_WEB: Final = "staff_web"
CHANNEL_SIMULATOR: Final = "simulator"
CHANNEL_SYSTEM: Final = "system"

VALID_CHANNELS: Final[frozenset[str]] = frozenset(
    {
        CHANNEL_WHATSAPP,
        CHANNEL_SMS,
        CHANNEL_EMAIL,
        CHANNEL_STAFF_WEB,
        CHANNEL_SIMULATOR,
        CHANNEL_SYSTEM,
    }
)


def _staff_account() -> uuid.UUID | None:
    """The account the current request is signed in as, if a person is behind it."""
    context = get_context()
    if context.actor_kind is not ActorKind.STAFF or context.actor_id is None:
        return None
    try:
        return uuid.UUID(context.actor_id)
    except ValueError:
        return None


def _check_channel(channel: str) -> None:
    # Raised rather than defaulted, for the reason the actor is: a channel silently
    # filed under another makes the by-channel numbers wrong, and wrong quietly.
    if channel not in VALID_CHANNELS:
        raise ValueError(f"channel must be one of {sorted(VALID_CHANNELS)}, got {channel!r}")


async def record_event(
    session: AsyncSession,
    *,
    appointment: Appointment,
    kind: AppointmentEventKind,
    actor: str,
    channel: str,
    reason: str | None = None,
    occurred_at: dt.datetime | None = None,
    cancelled_by: CancelledBy | None = None,
) -> AppointmentEvent:
    """Record one event, in the caller's transaction.

    Takes the `Appointment` rather than its id, because the event denormalises
    the doctor and the location from it: passing an id would mean re-reading
    the row, and a second read is a second chance to read a different row.

    Flushes but never commits. ADR-14 requires the event and the change to
    share a transaction, and a commit here would break that in the one
    direction that matters -- the event landing while the change rolls back.
    """
    if actor not in VALID_ACTORS:
        # Raised rather than defaulted: an unrecognised actor silently filed as
        # `system` would make the patient-versus-staff split in the funnel
        # wrong, and wrong quietly.
        raise ValueError(f"actor must be one of {sorted(VALID_ACTORS)}, got {actor!r}")
    _check_channel(channel)

    event = AppointmentEvent(
        clinic_id=appointment.clinic_id,
        appointment_id=appointment.id,
        doctor_id=appointment.doctor_id,
        location_id=appointment.location_id,
        kind=kind,
        actor=actor,
        actor_user_id=_staff_account() if actor == ACTOR_STAFF else None,
        channel=channel,
        reason=reason,
        cancelled_by=cancelled_by,
    )
    if occurred_at is not None:
        # Only set when the caller knows better than the server clock, which
        # is a backfill or a test. Left to the column default otherwise, so
        # the ordering of two events in one transaction is the database's.
        event.occurred_at = occurred_at
    session.add(event)
    await session.flush()
    return event


async def record_offer(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    doctor_id: uuid.UUID,
    location_id: uuid.UUID,
    appointment_id: uuid.UUID,
    count: int,
    channel: str,
) -> AppointmentEvent:
    """Record that slots were proposed to a patient.

    Separate from `record_event` because an offer has no appointment to read
    the doctor and location from -- it happens *before* anything is booked,
    against the appointment being rescheduled. Rev3 names `offered` in the
    funnel, and it is the denominator of the only metric that measures the bot
    rather than the clinic: slots proposed against slots accepted.

    `count` goes in `reason` because that column is the event's free text and a
    separate integer column would be dead weight on every other kind. Stored
    as a plain number so a report can read it back.
    """
    _check_channel(channel)
    event = AppointmentEvent(
        clinic_id=clinic_id,
        appointment_id=appointment_id,
        doctor_id=doctor_id,
        location_id=location_id,
        kind=AppointmentEventKind.OFFERED,
        actor=ACTOR_SYSTEM,
        channel=channel,
        reason=str(count),
    )
    session.add(event)
    await session.flush()
    return event
