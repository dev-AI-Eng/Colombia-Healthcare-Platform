"""Run one patient message through the conversation graph.

The simulator's route and the WhatsApp webhook both call this, so a message
reaches the same pipeline whichever door it came through (the M4 exit
criterion: "a message on any channel reaches the same orchestrator pipeline
unmodified"). It lives in the conversation context because the contexts may not
import the API layer, and because choosing the generator and building the graph
is conversation logic, not HTTP.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from typing import Final, cast

from sqlalchemy.ext.asyncio import AsyncSession

from src.conversation import templates as T
from src.conversation.generator import generate as generate_draft
from src.conversation.graph import Dependencies, build_graph
from src.conversation.judge import judge as model_judge
from src.conversation.state import ConversationState, Draft, initial
from src.conversation.validator import MessageKind, Verdict
from src.core.config import Settings
from src.scheduling import reminders

#: The template each intent implies, and the gate's name for its kind.
TEMPLATE_FOR: Final[dict[str, tuple[MessageKind, str]]] = {
    "confirm": (MessageKind.CONFIRMATION, T.CONFIRMED),
    "cancel": (MessageKind.CANCELLATION, T.CANCELLED),
    "reschedule": (MessageKind.SLOT_OFFER, T.OFFER_INTRO),
    "choose": (MessageKind.CONFIRMATION, T.RESCHEDULED),
    "unclear": (MessageKind.FALLBACK, T.NOT_UNDERSTOOD),
}


#: The client's own texts go out in his exact words, so no model writes a sentence in front of
#: them, even where one is configured (ADR-01a): the list of dates, the message for a chosen
#: date, and (his decision of 22 December) the confirmation and the cancellation. With a model
#: writing their courtesy sentence, a provider failure turned a done cancellation into "staff
#: will call you". A reply the patient wrote that matches none of these is still model-written.
CLIENT_WORDED: Final = frozenset({"reschedule", "choose", "confirm", "cancel"})


def prototype_generator() -> Callable[[ConversationState], Draft]:
    """Render the pre-approved template this intent implies.

    Returns an unapprovable draft when a fact is missing rather than raising,
    so the gate reports it and the retry bound applies -- a render failure is a
    draft that cannot be sent, which is exactly what the gate is for.
    """

    def generate(state: ConversationState) -> Draft:
        kind, template = TEMPLATE_FOR.get(
            state["intent"].value, (MessageKind.FALLBACK, T.STAFF_WILL_CALL)
        )
        try:
            text = (
                T.render_offer(state["verified_facts"])
                if kind is MessageKind.SLOT_OFFER
                else T.render(template, state["verified_facts"])
            )
        except T.MissingFact as error:
            # `refused`: a marker is never a message. Without it the gate judged the marker
            # on its own text, and a kind that needs no fact (an unclear reply) approved it.
            return Draft(
                text=f"[no renderizable: {error}]", kind=kind, templated=True, refused=True
            )
        return Draft(text=text, kind=kind, templated=True)

    return generate


def generator_for(settings: Settings) -> Callable[[ConversationState], Draft]:
    """The model generator when a key is set, the templated one otherwise.

    Both are drafted from the same `verified_facts` and both face the same
    gate; the difference is phrasing, and whether a provider is reachable.
    Falling back rather than failing means the demo works on a machine with no
    keys -- which is every machine running the test suite (§6) -- while a
    configured install exercises the real generator/validator/evaluator
    pipeline M3's deliverable names.

    A generated draft is marked non-templated, so it also faces the model
    judge; a templated one does not, because ADR-01a exempts wording a person
    already approved.
    """
    templated = prototype_generator()
    if settings.openai_api_key.get_secret_value():

        def model_backed(state: ConversationState) -> Draft:
            if state["intent"].value in CLIENT_WORDED:
                return templated(state)
            return generate_draft(state, settings=settings)

        return model_backed
    return templated


def dependencies(session: AsyncSession, settings: Settings, *, channel: str) -> Dependencies:
    """What the graph and its nodes need: the generator this install uses, and the judge."""

    def judge(message: str) -> Verdict:
        # The real judge when both provider keys are set; otherwise it reports
        # unavailable and the graph escalates. Templated drafts never reach it
        # (ADR-01a), so the prototype runs either way.
        return model_judge(message, settings=settings)

    return Dependencies(
        session=session,
        settings=settings,
        generate=generator_for(settings),
        judge=judge,
        channel=channel,
    )


async def run(
    session: AsyncSession,
    settings: Settings,
    *,
    clinic_id: uuid.UUID,
    sender_bidx: bytes,
    text: str,
    now: dt.datetime,
    channel: str,
) -> ConversationState:
    """One turn: identify, consent, classify, act, gate, dispatch.

    `sender_bidx` is the blind index of the canonical number, never the number
    (ADR-18); the graph resolves the patient from it, so the caller names no
    patient and no appointment (rule 3). `channel` goes to the graph's
    dependencies, which stamp it on every event the turn causes.
    """

    graph = build_graph(dependencies(session, settings, channel=channel))
    state = initial(
        thread_id=f"{clinic_id}:{sender_bidx.hex()[:16]}",
        clinic_id=clinic_id,
        channel=channel,
        sender_bidx=sender_bidx,
        inbound_text=text,
        now=now,
    )
    # `ainvoke` is typed as returning a plain dict, so the narrowing happens once here.
    final = cast(ConversationState, await graph.ainvoke(state))
    patient_id = final["patient"].patient_id
    if patient_id is not None:
        # The patient wrote, so the no-reply ladder stops for their upcoming appointments.
        # In this turn's transaction: a turn that rolls back did not reach anyone either.
        await reminders.record_reply(session, clinic_id=clinic_id, patient_id=patient_id, now=now)
    return final
