"""The clinic protocol knowledge base over HTTP (M10 store, M11 screen).

The route-coverage suite already proves these routes are administrator-only and
that a change leaves an audit entry. What is here is the behaviour that matters
on its own: an administrator sets and reads a protocol, a protocol can be
retired without being deleted, and content that would give medical advice is
refused at save time rather than stored and dropped later (rule 5).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.integration.factories import Graph, commit, create_graph, sign_in


@pytest.fixture
async def clinic(session: AsyncSession, client: TestClient) -> tuple[TestClient, Graph]:
    graph = await create_graph(session)
    await commit(session, graph)
    return sign_in(client, graph.admin), graph


async def test_the_administrator_sets_and_reads_a_protocol(
    clinic: tuple[TestClient, Graph],
) -> None:
    client, _ = clinic
    assert client.get("/review/protocols").json() == []

    saved = client.put(
        "/review/protocols/confirmation",
        json={
            "title": "Nota de confirmación",
            "content": "Recuerde traer su documento de identidad.",
            "active": True,
        },
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["content"] == "Recuerde traer su documento de identidad."

    listed = client.get("/review/protocols").json()
    assert len(listed) == 1
    assert (listed[0]["topic"], listed[0]["active"]) == ("confirmation", True)


async def test_a_protocol_can_be_retired_without_being_deleted(
    clinic: tuple[TestClient, Graph],
) -> None:
    client, _ = clinic
    client.put(
        "/review/protocols/confirmation",
        json={"title": "Nota", "content": "Recuerde traer su documento.", "active": True},
    )
    retired = client.put(
        "/review/protocols/confirmation",
        json={"title": "Nota", "content": "Recuerde traer su documento.", "active": False},
    )
    assert retired.status_code == 200, retired.text
    assert retired.json()["active"] is False
    # Kept, not deleted: still listed, just inactive.
    assert len(client.get("/review/protocols").json()) == 1


async def test_content_with_medical_advice_is_refused(
    clinic: tuple[TestClient, Graph],
) -> None:
    client, _ = clinic
    refused = client.put(
        "/review/protocols/confirmation",
        json={
            "title": "Mala",
            "content": "Tome dos tabletas de ibuprofeno antes de venir.",
            "active": True,
        },
    )
    assert refused.status_code == 422, refused.text
    # A Spanish sentence the receptionist can act on, naming no English rule.
    assert "consejo médico" in refused.json()["detail"]
    # Nothing was stored.
    assert client.get("/review/protocols").json() == []


async def test_an_unknown_topic_is_refused(clinic: tuple[TestClient, Graph]) -> None:
    client, _ = clinic
    answer = client.put(
        "/review/protocols/nonsense",
        json={"title": "x", "content": "Recuerde traer su documento.", "active": True},
    )
    assert answer.status_code == 422, answer.text
