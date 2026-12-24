"""The queue of pending cases: what a member of staff sees, and how a case is closed.

The client's words: each case shows why, who or what created it, how to reach the patient, the
appointment, and a "resolved" with a note, by whom and when.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.registry.models import Patient
from src.scheduling.models import AppointmentStatus, Escalation, EscalationReason
from tests.integration.factories import (
    RESOLVED,
    Graph,
    appointment,
    at,
    commit,
    create_graph,
    sign_in,
)


@pytest.fixture
async def clinic(session: AsyncSession, client: TestClient) -> tuple[TestClient, Graph]:
    graph = await create_graph(session)
    return sign_in(client, graph.staff), graph


async def _open(session: AsyncSession, graph: Graph, reason: EscalationReason, **more: Any) -> str:
    case = Escalation(
        clinic_id=graph.clinic_id,
        reason=reason,
        detail_es="Texto para recepción.",
        context={},
        **{"patient_id": graph.patient_id, **more},
    )
    session.add(case)
    await commit(session, graph)
    return str(case.id)


def _cases(client: TestClient) -> list[dict[str, Any]]:
    answer = client.get("/review/escalations")
    assert answer.status_code == 200, answer.text
    items: list[dict[str, Any]] = answer.json()["items"]
    return items


async def test_a_case_says_who_it_is_about_and_which_appointment(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    booking = appointment(graph, at(5, 9))
    session.add(booking)
    await session.flush()
    await _open(session, graph, EscalationReason.NO_ACCEPTABLE_SLOT, appointment_id=booking.id)

    [case] = _cases(client)

    assert case["patient_name"] == "Ana Gómez Ruiz"
    masked = [case[f"patient_{field}_masked"] for field in ("document", "phone", "email")]
    assert [
        value.endswith(end) for value, end in zip(masked, ("4050", "2233", ".com"), strict=True)
    ]
    assert all("*" in value for value in masked), masked
    assert case["appointment"] == {
        "id": str(booking.id),
        "start": at(5, 9).isoformat(),
        "end": at(5, 9, 20).isoformat(),
        "status": "scheduled",
        "doctor_name": "Sara Betancur de la Cruz",
        "location_name": "Sede",
        "appointment_type": "Consulta",
    }


@pytest.mark.parametrize(
    ("reason", "origin"),
    [
        (EscalationReason.PATIENT_ASKED_FOR_A_HUMAN, "patient"),
        (EscalationReason.ATTENDANCE_UNRECORDED, "daily_check"),
        (EscalationReason.CLINICAL_CONCERN, "agent"),
    ],
)
async def test_a_case_says_who_or_what_opened_it(
    clinic: tuple[TestClient, Graph],
    session: AsyncSession,
    reason: EscalationReason,
    origin: str,
) -> None:
    client, graph = clinic
    booking = appointment(graph, at(5, 9))
    session.add(booking)
    await session.flush()
    await _open(session, graph, reason, appointment_id=booking.id)
    assert _cases(client)[0]["origin"] == origin


async def test_a_case_about_an_appointment_that_no_longer_stands_waits_its_turn(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    soon = appointment(graph, at(5, 9), status=AppointmentStatus.CANCELLED)
    later = appointment(graph, at(9, 9))
    session.add_all([soon, later])
    await session.flush()
    urgent = await _open(
        session, graph, EscalationReason.NO_ACCEPTABLE_SLOT, appointment_id=later.id
    )
    await _open(session, graph, EscalationReason.CLINICAL_CONCERN, appointment_id=soon.id)

    first, second = _cases(client)

    assert first["id"] == urgent
    assert second["appointment"]["status"] == "cancelled"


async def test_closing_a_case_keeps_the_note_who_and_when(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    case = await _open(session, graph, EscalationReason.PATIENT_ASKED_FOR_A_HUMAN)
    path = f"/review/escalations/{case}/resolve"
    for nothing in ({}, {"note": "  "}, {"note": "ok"}, {"note": "x" * 501}):
        assert client.post(path, json=nothing).status_code == 422, nothing

    assert client.post(path, json=RESOLVED).status_code == 200

    # Read back as somebody else would, not from the answer to closing it.
    sign_in(client, graph.admin)
    [closed] = _cases(client)
    assert closed["status"] == "resolved"
    assert closed["resolution_note"] == RESOLVED["note"]
    assert closed["resolved_by_name"] == "Mateo Recepción"
    assert closed["resolved_at"] is not None


async def test_a_case_with_nobody_known_is_listed_and_one_of_a_deleted_patient_is_not(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    unknown = await _open(session, graph, EscalationReason.CLINICAL_CONCERN, patient_id=None)
    await _open(session, graph, EscalationReason.CLINICAL_CONCERN)
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.deleted_at = at(1, 8)
    await session.commit()

    [case] = _cases(client)

    assert (case["id"], case["patient_name"], case["appointment"]) == (unknown, None, None)
