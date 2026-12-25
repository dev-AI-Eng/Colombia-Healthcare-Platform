"""The clinic protocol knowledge base and its retrieval tool (M10).

The store and the tool, against a real database. M10's exit criterion -- that a
message stating protocol content is evaluator-gated and traces to one entry --
is proven end to end through the graph in `test_conversation_graph.py`
(`-k protocol`); what is here is the pieces that feed it: the store is read and
written under clinic scope, and the tool gates clinic text (rule 5) before it
can become a fact.
"""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AuditContext
from src.conversation import tools
from src.knowledge import repository as knowledge
from src.knowledge.models import ProtocolTopic
from tests.integration.factories import create_graph


@pytest.fixture(autouse=True)
def _audited(staff_context: AuditContext) -> AuditContext:
    """Bind an audit context: `create_graph` signs accounts in, which records."""
    return staff_context


async def test_set_protocol_creates_then_updates_the_same_row(session: AsyncSession) -> None:
    """Upsert on `(clinic, topic)`: re-running it edits the wording rather than
    violating the unique constraint, so an operator can correct a typo."""
    graph = await create_graph(session)

    first = await knowledge.set_protocol(
        session,
        clinic_id=graph.clinic_id,
        topic=ProtocolTopic.CONFIRMATION,
        title="Nota",
        content="Traiga su documento.",
    )
    again = await knowledge.set_protocol(
        session,
        clinic_id=graph.clinic_id,
        topic=ProtocolTopic.CONFIRMATION,
        title="Nota",
        content="Traiga su documento de identidad.",
    )

    assert again.id == first.id
    assert again.content == "Traiga su documento de identidad."


async def test_protocol_for_ignores_an_inactive_entry(session: AsyncSession) -> None:
    """A retired protocol is kept but not drawn on, so turning it off is not a delete."""
    graph = await create_graph(session)
    protocol = await knowledge.set_protocol(
        session,
        clinic_id=graph.clinic_id,
        topic=ProtocolTopic.CONFIRMATION,
        title="Nota",
        content="Traiga su documento.",
    )

    assert (
        await knowledge.protocol_for(
            session, clinic_id=graph.clinic_id, topic=ProtocolTopic.CONFIRMATION
        )
        is not None
    )

    protocol.active = False
    await session.flush()

    assert (
        await knowledge.protocol_for(
            session, clinic_id=graph.clinic_id, topic=ProtocolTopic.CONFIRMATION
        )
        is None
    )


async def test_lookup_protocol_returns_the_content_and_the_entry_id(session: AsyncSession) -> None:
    """The retrieval tool: a benign protocol becomes a `clinic_note` fact carrying
    the entry's id, which is what makes a message traceable to one entry."""
    graph = await create_graph(session)
    protocol = await knowledge.set_protocol(
        session,
        clinic_id=graph.clinic_id,
        topic=ProtocolTopic.CONFIRMATION,
        title="Nota",
        content="Recuerde traer su documento de identidad.",
    )

    result = await tools.lookup_protocol(
        session, clinic_id=graph.clinic_id, topic=ProtocolTopic.CONFIRMATION
    )
    facts = result.facts.build()

    assert result.ok
    assert facts.clinic_note == "Recuerde traer su documento de identidad."
    assert facts.clinic_note_id == protocol.id


async def test_lookup_protocol_drops_a_protocol_with_medical_advice(session: AsyncSession) -> None:
    """Rule 5: a protocol that gives a dosage is dropped before it can be a fact,
    and `detail` names why, so the graph can log it. It never becomes a note."""
    graph = await create_graph(session)
    await knowledge.set_protocol(
        session,
        clinic_id=graph.clinic_id,
        topic=ProtocolTopic.CONFIRMATION,
        title="Mala",
        content="Tome dos tabletas de acetaminofén antes de venir.",
    )

    result = await tools.lookup_protocol(
        session, clinic_id=graph.clinic_id, topic=ProtocolTopic.CONFIRMATION
    )
    facts = result.facts.build()

    assert result.ok, "a dropped protocol is not a tool failure; there is simply nothing to add"
    assert facts.clinic_note is None
    assert facts.clinic_note_id is None
    assert result.detail.startswith("dropped:")
    assert "dosage" in result.detail


async def test_lookup_protocol_is_empty_when_the_clinic_has_none(session: AsyncSession) -> None:
    """No protocol is an ordinary answer: the note comes from settings instead."""
    graph = await create_graph(session)

    result = await tools.lookup_protocol(
        session, clinic_id=graph.clinic_id, topic=ProtocolTopic.CONFIRMATION
    )

    assert result.ok
    assert result.facts.build().clinic_note is None
    assert result.detail == "none"
