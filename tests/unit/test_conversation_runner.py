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


@pytest.mark.parametrize(
    "intent", [Intent.CONFIRM, Intent.CANCEL, Intent.RESCHEDULE, Intent.CHOOSE]
)
def test_the_clients_messages_never_reach_a_model_even_with_a_key(
    intent: Intent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client's decision of 22 December: the confirmation and cancellation stay the texts he
    approved, like every message of his flow. With a model writing their courtesy sentence, a
    provider failure turned a done cancellation into "staff will call you"."""
    from src.conversation import runner
    from src.core.config import Settings

    def no_model(*_: object, **__: object) -> None:
        raise AssertionError("a client-worded message was sent to the model")

    monkeypatch.setattr(runner, "generate_draft", no_model)
    generate = runner.generator_for(Settings(_env_file=None, openai_api_key="sk-test"))  # type: ignore[call-arg]
    draft = generate({"intent": intent, "verified_facts": VerifiedFacts()})  # type: ignore[typeddict-item]

    assert draft.templated is True
