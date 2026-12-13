"""The simulator's and the webhook's shared generator never lets a marker become a message."""

from __future__ import annotations

import pytest

from src.conversation.facts import VerifiedFacts
from src.conversation.runner import prototype_generator
from src.conversation.state import Intent


@pytest.mark.parametrize(
    "intent", [Intent.UNCLEAR, Intent.CANCEL, Intent.CONFIRM, Intent.RESCHEDULE]
)
def test_a_template_that_cannot_be_filled_is_a_refused_draft_not_a_message(intent: Intent) -> None:
    """Found when the webhook sent "[no renderizable: ... clinic_phone]" to a patient: a kind
    that needs no fact approved the marker. Rule 18: a failed generation is never a message."""
    draft = prototype_generator()({"intent": intent, "verified_facts": VerifiedFacts()})  # type: ignore[typeddict-item]

    assert draft.refused is True
    assert draft.text.startswith("[no renderizable")
