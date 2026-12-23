"""One HTTP route over the conversation graph, for the M3 prototype.

Rev3's M3 deliverable is "full conversation flow demo on the prototyping
platform", validated on "a lightweight chatbot testing platform". This is that
surface: a staff screen posts what a patient would write and gets back the
reply, the intent, and — the part that matters for review — **what the gate
decided and why**.

Showing the verdict is the point. A demo that only showed the outgoing message
would prove the pipeline produces Spanish; it would not show that a fabricated
fact was caught, which draft attempt caught it, or that an unapproved draft
never reached the patient. Those are M3's exit criteria, and they are invisible
unless the route reports them.

It lives under `/review` for the same reason the M2 write routes do: that is
where the access gate already is. `require_synthetic_review` mounts it only in
synthetic-data mode, and `app.py` requires a loopback Host for the whole
surface.

No provider is called. `generate` renders a pre-approved template (ADR-01a), so
the graph runs deterministically and the gate still inspects every draft. M4
swaps a model generator in behind the same seam, and nothing here changes.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated, Final, cast

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from src.api.dependencies import ClinicScopeDep, SessionDep, SettingsDep
from src.api.review.live import TOPIC_APPOINTMENTS, TOPIC_ESCALATIONS, notify
from src.api.review.patient_auth import canonical_phone
from src.conversation import graph, runner
from src.conversation import templates as T
from src.conversation.facts import VerifiedFacts
from src.conversation.state import ConversationState, Intent, Stop, initial
from src.conversation.validator import MessageKind
from src.core.crypto import blind_index
from src.scheduling import reminders
from src.scheduling.events import CHANNEL_SIMULATOR
from src.workers import reminder_dispatch

router = APIRouter()

#: The intents that confirm, cancel or move an appointment. A turn with one of
#: these may have changed the diary, so dashboards watching it are told. A
#: notice that turns out to be unneeded costs a re-fetch, which is cheaper than
#: a screen showing a diary that no longer exists.
CHANGES_THE_DIARY: Final = frozenset(
    {Intent.CONFIRM, Intent.CANCEL, Intent.CHOOSE, Intent.RESCHEDULE}
)


#: Which template the prototype's generator renders for each intent. In M4 a
#: model drafts these; the mapping is what makes M3 runnable without one, and
#: it is deliberately explicit rather than inferred, so a reviewer can see
#: which wording a given reply produced.
class TurnIn(BaseModel):
    """What a patient would send.

    `sender_phone` is a phone number, not a patient id, and that is the point:
    the graph resolves the patient from the number's blind index exactly as a
    real channel would (ADR-18). Letting the caller name a patient directly
    would skip the step the demo is meant to show.
    """

    sender_phone: Annotated[str, Field(min_length=5, max_length=20)]
    text: Annotated[str, Field(min_length=0, max_length=2000)]
    #: Overridable so a reviewer can drive a hold to its expiry without
    #: waiting fifteen minutes. The engine takes the clock as a parameter
    #: everywhere for the same reason.
    now: dt.datetime | None = None


class FindingOut(BaseModel):
    reason: str
    span: str
    detail: str


class DraftOut(BaseModel):
    """One attempt, and what the gate said about it.

    Every attempt is returned, not just the last. ADR-23 escalates "carrying
    the full draft history", and a reviewer checking the retry bound needs to
    count them.
    """

    text: str
    #: What the model wrote, when one did; the rest of `text` is the facts
    #: block code rendered (ADR-02). Shown so a reviewer can see the split.
    authored: str | None
    kind: str
    approved: bool
    templated: bool
    findings: list[FindingOut]


class TurnOut(BaseModel):
    intent: str
    #: Set when the turn ended early, naming which of the eight exits it took.
    stop: str | None
    #: What would be sent to the patient. None means nothing is sent, which is
    #: only ever the result of a routing bug -- every designed path replies.
    outbound_text: str | None
    drafts: list[DraftOut]
    attempts: int
    reason_codes: list[str]
    patient_resolved: bool
    escalation_id: uuid.UUID | None
    #: Facts the message was allowed to state, so a reviewer can see that the
    #: reply contains nothing else (rule 4).
    verified_facts: dict[str, str]


def _facts_for_display(facts: VerifiedFacts) -> dict[str, str]:
    """The verified facts, flattened for a screen.

    Rendered through the same helpers the templates use, so what a reviewer
    reads is what a message could have said -- not a different formatting of
    the same instant.
    """
    out: dict[str, str] = {}
    for name in ("doctor_name", "specialty", "clinic_name", "clinic_phone", "patient_given_name"):
        value = getattr(facts, name, None)
        if value:
            out[name] = str(value)
    if facts.arrive_minutes_early is not None:
        out["arrive_minutes_early"] = str(facts.arrive_minutes_early)
    for index, slot in enumerate(facts.all_times()):
        label = "appointment" if index == 0 and facts.appointment_starts_at else f"slot_{index}"
        out[label] = f"{slot.date_text} {slot.time_text}"
    return out


@router.post(
    "/conversation/turn",
    response_model=TurnOut,
    status_code=status.HTTP_200_OK,
    summary="Run one conversation turn through the graph",
)
async def run_turn(
    body: TurnIn,
    session: SessionDep,
    scope: ClinicScopeDep,
    settings: SettingsDep,
) -> TurnOut:
    """Drive the real graph: identify, consent, classify, act, gate, dispatch.

    Always 200, even when the turn ends early or nothing is sent. An early exit
    is a designed outcome with its own template, not an error, and returning
    4xx for "this number is not registered" would make the demo look broken
    where it is working.
    """
    now = body.now or dt.datetime.now(tz=dt.UTC)
    # Canonicalised before the blind index (§7): "300 111 2233" and
    # "+573001112233" are one patient, and an uncanonicalised lookup would
    # answer the first as an unknown number. A malformed number is a 422.
    sender = blind_index(canonical_phone(body.sender_phone))

    final = await runner.run(
        session,
        settings,
        clinic_id=scope.clinic_id,
        sender_bidx=sender,
        text=body.text,
        now=now,
        channel=CHANNEL_SIMULATOR,
    )

    # Every other write route tells the open dashboards; this one confirms,
    # cancels and moves appointments and opens cases, so it does too. The
    # notices carry no patient data: they say a topic changed in this clinic.
    if final["intent"] in CHANGES_THE_DIARY:
        notify(scope.clinic_id, TOPIC_APPOINTMENTS)
    if final.get("escalation_id") is not None:
        notify(scope.clinic_id, TOPIC_ESCALATIONS)

    return TurnOut(
        intent=final["intent"].value,
        stop=stopped.value if (stopped := final.get("stop")) else None,
        outbound_text=final.get("outbound_text"),
        drafts=[
            DraftOut(
                text=draft.text,
                authored=draft.authored,
                kind=draft.kind.value,
                approved=draft.approved,
                templated=draft.templated,
                findings=[
                    FindingOut(reason=f.reason.value, span=f.span, detail=f.detail)
                    for f in draft.findings
                ],
            )
            for draft in final.get("drafts", ())
        ],
        attempts=final.get("attempt", 0),
        reason_codes=list(final.get("reason_codes", ())),
        patient_resolved=final["patient"].is_resolved,
        escalation_id=final.get("escalation_id"),
        verified_facts=_facts_for_display(final["verified_facts"]),
    )


class ReminderIn(BaseModel):
    """Whose reminder to send: the patient's number, resolved exactly as a turn resolves it."""

    sender_phone: Annotated[str, Field(min_length=5, max_length=20)]
    now: dt.datetime | None = None


#: The reminder is not an answer to anything, so it has no intent of its own.
REMINDER_INTENT: Final = "reminder"


def _no_reminder(state: ConversationState, stop: Stop) -> TurnOut:
    """Nothing sent: the clinic sends no reminder to this number, and says so."""
    return TurnOut(
        intent=REMINDER_INTENT,
        stop=stop.value,
        outbound_text=None,
        drafts=[],
        attempts=0,
        reason_codes=[],
        patient_resolved=state["patient"].is_resolved,
        escalation_id=None,
        verified_facts={},
    )


@router.post(
    "/conversation/reminder",
    response_model=TurnOut,
    status_code=status.HTTP_200_OK,
    summary="Send the appointment reminder that opens the conversation",
)
async def send_reminder(
    body: ReminderIn,
    session: SessionDep,
    scope: ClinicScopeDep,
    settings: SettingsDep,
) -> TurnOut:
    """The first message of the flow: the reminder the clinic sends, as the patient sees it.

    The client's M4 request: without it the simulator started at the patient's reply. The
    patient comes from the number by the graph's own `identify` and `consent` nodes, the
    appointment is the one a reply would act on, and the text comes from the dispatcher's
    `compose`: the approved template, filled from verified facts and passed through the
    deterministic gate. Nothing reaches a provider; the simulator is the channel.

    An approved reminder is recorded as sent, as the dispatcher records it. That is what
    makes a following "1", "2" or "3" an answer to the reminder's options (`graph.act`
    reads a bare number that way only once a reminder went out), and it starts the
    no-reply clock, as a real reminder would.
    """
    now = body.now or dt.datetime.now(tz=dt.UTC)
    sender = blind_index(canonical_phone(body.sender_phone))
    deps = runner.dependencies(session, settings, channel=CHANNEL_SIMULATOR)
    state = initial(
        thread_id=f"{scope.clinic_id}:{sender.hex()[:16]}",
        clinic_id=scope.clinic_id,
        channel=CHANNEL_SIMULATOR,
        sender_bidx=sender,
        inbound_text="",
        now=now,
    )
    for node in (graph.identify, graph.consent):
        state = cast(ConversationState, {**state, **await node(state, deps=deps)})
        if (stop := state.get("stop")) is not None:
            return _no_reminder(state, stop)
    patient = state["patient"]
    if patient.consent_withdrawn or patient.patient_id is None:
        return _no_reminder(state, Stop.OPTED_OUT)

    appointment = await graph.active_appointment(state, deps, patient.patient_id)
    if appointment is None or appointment.status not in reminders.REMINDABLE:
        return _no_reminder(state, Stop.NO_APPOINTMENT)

    # The message the dispatcher would send at this moment: the first one until it has gone out,
    # then a reminder (the 24h one wins inside both windows; an appointment further out is
    # reminded as if 48h away).
    starts_at = appointment.during.lower
    soon = starts_at is not None and starts_at - now <= reminders.WINDOWS["24h"]
    kind: reminders.ReminderKind = "24h" if soon else "48h"
    if appointment.first_message_sent_at is None:
        kind = "first"

    try:
        reminder = await reminder_dispatch.compose(
            session,
            clinic_id=scope.clinic_id,
            appointment=appointment,
            given_name=patient.given_name,
            kind=kind,
        )
    except T.MissingFact as error:
        # Shown as a refused draft, as a turn shows one: the dispatcher skips this reminder.
        return TurnOut(
            intent=REMINDER_INTENT,
            stop=None,
            outbound_text=None,
            drafts=[
                DraftOut(
                    text=f"[no renderizable: {error}]",
                    authored=None,
                    kind=MessageKind.REMINDER.value,
                    approved=False,
                    templated=True,
                    findings=[],
                )
            ],
            attempts=1,
            reason_codes=[],
            patient_resolved=True,
            escalation_id=None,
            verified_facts={},
        )

    approved = reminder.verdict.approved
    if approved:
        await reminders.mark_sent(
            session,
            clinic_id=scope.clinic_id,
            appointment_id=appointment.id,
            kind=kind,
            now=now,
        )
        notify(scope.clinic_id, TOPIC_APPOINTMENTS)

    return TurnOut(
        intent=REMINDER_INTENT,
        stop=None,
        outbound_text=reminder.text if approved else None,
        drafts=[
            DraftOut(
                text=reminder.text,
                authored=None,
                kind=MessageKind.REMINDER.value,
                approved=approved,
                templated=True,
                findings=[
                    FindingOut(reason=f.reason.value, span=f.span, detail=f.detail)
                    for f in reminder.verdict.findings
                ],
            )
        ],
        attempts=1,
        reason_codes=list(reminder.verdict.reason_codes),
        patient_resolved=True,
        escalation_id=None,
        verified_facts=_facts_for_display(reminder.facts),
    )
