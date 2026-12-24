"""Finding a patient by name, reaching them, correcting their record, and their authorizations.

What each of these must never do is the point: a search leaves no trace of what was typed but
says it happened, contact data opens for one pending case and no other, and a changed phone
stops opening the patient's appointments to whoever has the old one.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.models import AccessLogEntry
from src.core.crypto import blind_index
from src.core.timezones import BOGOTA
from src.registry.models import DocumentType, Patient
from src.scheduling.models import Escalation, EscalationReason, EscalationStatus
from tests.integration.factories import (
    DOCUMENT,
    PHONE,
    Graph,
    add_patient_records,
    at,
    commit,
    create_graph,
    sign_in,
)

NEW_PHONE = "+573154445566"


@pytest.fixture
async def clinic(session: AsyncSession, client: TestClient) -> tuple[TestClient, Graph]:
    """Ana Gómez Ruiz, who shares a phone with Tomás, and a receptionist signed in."""
    graph = await create_graph(session, hours=True)
    await add_patient_records(session, graph)
    return sign_in(client, graph.staff), graph


def _patient(graph: Graph, given: str, family: str) -> Patient:
    number = str(uuid.uuid4().int)[:10]
    return Patient(
        clinic_id=graph.clinic_id,
        document_type=DocumentType.CC,
        document_number=number,
        document_number_bidx=blind_index(number),
        given_names=given,
        family_names=family,
    )


async def _case(session: AsyncSession, graph: Graph, **more: Any) -> str:
    case = Escalation(
        clinic_id=graph.clinic_id,
        reason=EscalationReason.PATIENT_ASKED_FOR_A_HUMAN,
        detail_es="Pidió hablar con una persona.",
        context={},
        **{"patient_id": graph.patient_id, "status": EscalationStatus.OPEN, **more},
    )
    session.add(case)
    await commit(session, graph)
    return str(case.id)


async def _last_entry(session: AsyncSession, resource: str) -> AccessLogEntry:
    entry = await session.scalar(
        select(AccessLogEntry)
        .where(AccessLogEntry.resource == resource)
        .order_by(AccessLogEntry.id.desc())
        .limit(1)
    )
    assert entry is not None
    return entry


# ----------------------------------------------------------------- by name


def _named(client: TestClient, name: str) -> dict[str, Any]:
    answer = client.get("/review/patients", params={"name": name})
    assert answer.status_code == 200, answer.text
    body: dict[str, Any] = answer.json()
    return body


@pytest.mark.parametrize("typed", ["ana", "GOMEZ", "góm", "ruiz ana", "  Ana   Gómez Ruiz ", "uiz"])
def test_a_patient_is_found_by_any_part_of_their_name(
    clinic: tuple[TestClient, Graph], typed: str
) -> None:
    client, graph = clinic
    found = {item["id"] for item in _named(client, typed)["items"]}
    assert str(graph.patient_id) in found, typed


def test_every_word_has_to_match(clinic: tuple[TestClient, Graph]) -> None:
    client, _ = clinic
    assert _named(client, "ana perez")["total"] == 0


async def test_a_common_name_shows_twenty_and_says_how_many_there_are(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    session.add_all(_patient(graph, f"María {n:02}", "Rodríguez") for n in range(23))
    deleted = _patient(graph, "María 99", "Rodríguez")
    deleted.deleted_at = at(1, 8)
    session.add(deleted)
    await session.commit()

    body = _named(client, "rodriguez maria")

    assert (len(body["items"]), body["total"]) == (20, 23)
    assert [item["given_names"] for item in body["items"][:2]] == ["María 00", "María 01"]


async def test_a_search_by_name_stays_inside_the_clinic(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, _ = clinic
    other = await create_graph(session, name="Otra Clínica")
    await session.commit()
    found = {item["clinic_id"] for item in _named(client, "ana gomez")["items"]}
    assert str(other.clinic_id) not in found


@pytest.mark.parametrize("typed", ["a", "¿?", "a.", "x" * 81])
def test_too_little_to_search_by_says_so(clinic: tuple[TestClient, Graph], typed: str) -> None:
    client, _ = clinic
    answer = client.get("/review/patients", params={"name": typed})
    assert answer.status_code == 422, answer.text
    assert "dos letras" in answer.json()["detail"]


def test_an_empty_name_box_lists_everyone(clinic: tuple[TestClient, Graph]) -> None:
    client, _ = clinic
    assert _named(client, "  ")["total"] == 2


@pytest.mark.parametrize(("typed", "matches"), [("ana", 1), ("wilson", 0)])
async def test_a_search_is_recorded_without_what_was_typed(
    clinic: tuple[TestClient, Graph], session: AsyncSession, typed: str, matches: int
) -> None:
    """Even one that finds nobody: "not a patient here" is an answer about a person too."""
    client, _ = clinic
    _named(client, typed)
    entry = await session.scalar(
        select(AccessLogEntry).where(AccessLogEntry.detail["search"].astext == "name")
    )
    assert entry is not None
    assert entry.detail == {"search": "name", "matches": matches}


# ----------------------------------------------------------------- contact


def _contact(client: TestClient, patient: uuid.UUID, case: str | None) -> Any:
    return client.post(f"/review/patients/{patient}/contact", json={"escalation_id": case})


async def test_reception_reaches_the_patient_of_a_pending_case(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    case = await _case(session, graph)

    answer = _contact(client, graph.patient_id, case)

    assert answer.status_code == 200, answer.text
    assert answer.json() == {
        "document_type": "CC",
        "document_number": DOCUMENT,
        "phone_e164": PHONE,
        "email": "ana.gomez@example.com",
        "secondary_contact_name": None,
        "secondary_contact_phone": None,
    }
    entry = await _last_entry(session, "patients")
    assert (entry.action, entry.outcome) == ("disclose", None)
    assert entry.actor_id == str(graph.staff.id)
    assert entry.patient_id == graph.patient_id
    # What was shown, by name, and why. Never the values, and not the fields that are empty.
    assert entry.fields_disclosed == ["document_number", "phone_e164", "email"]
    assert entry.detail == {"case": case}


async def test_reception_reaches_nobody_else(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    """No case, a case already closed, somebody else's case, a case that does not exist."""
    client, graph = clinic
    closed = await _case(
        session, graph, status=EscalationStatus.RESOLVED, resolved_at=at(1, 8).astimezone(BOGOTA)
    )
    sibling = await session.scalar(select(Patient.id).where(Patient.id != graph.patient_id))
    assert sibling is not None
    another = await _case(session, graph, patient_id=sibling)
    for case in (None, closed, another, str(uuid.uuid4())):
        answer = _contact(client, graph.patient_id, case)
        assert answer.status_code == 403, (case, answer.text)
        assert DOCUMENT not in answer.text and PHONE not in answer.text
        entry = await _last_entry(session, "patients")
        assert (entry.action, entry.outcome) == ("disclose", "denied"), case
        assert entry.fields_disclosed is None, "an entry said something was shown"


async def test_the_administrator_needs_no_case(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    sign_in(client, graph.admin)
    assert _contact(client, graph.patient_id, None).json()["phone_e164"] == PHONE
    # One they name has to be real, because the audit entry says it was for that case.
    assert _contact(client, graph.patient_id, str(uuid.uuid4())).status_code == 403


# ------------------------------------------------------------ corrections


def _correct(client: TestClient, graph: Graph, **values: Any) -> Any:
    return client.patch(f"/review/patients/{graph.patient_id}", json=values)


def _known(client: TestClient, phone: str) -> bool:
    answer = client.post(
        "/review/conversation/turn", json={"sender_phone": phone, "text": "¿cuándo es mi cita?"}
    )
    assert answer.status_code == 200, answer.text
    return bool(answer.json()["stop"] != "unknown_sender")


def test_a_new_phone_is_who_the_agent_recognises_and_the_old_one_is_not(
    clinic: tuple[TestClient, Graph],
) -> None:
    """The old number may belong to a stranger by now, and it opens her appointments."""
    client, graph = clinic
    assert not _known(client, NEW_PHONE)

    answer = _correct(client, graph, phone="315 444 5566")

    assert answer.status_code == 200, answer.text
    assert answer.json()["phone_masked"].endswith("5566")
    assert _known(client, NEW_PHONE)
    bindings = client.get(f"/review/patients/{graph.patient_id}").json()["phone_bindings"]
    assert [b["revoked_at"] is None for b in bindings] == [False, True]
    # Tomás, who shared the old one, is still recognised at it.
    assert _known(client, PHONE)

    # And back: the number she had is hers again, not a second row.
    assert _correct(client, graph, phone=PHONE).status_code == 200
    assert not _known(client, NEW_PHONE)


async def test_only_what_was_sent_changes_and_the_entry_names_it(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    assert _correct(client, graph, neighborhood=" El Poblado ", email="").status_code == 200

    session.expire_all()
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    assert (patient.neighborhood, patient.email, patient.phone_e164) == ("El Poblado", None, PHONE)
    entry = await _last_entry(session, "patients")
    assert (entry.action, entry.detail) == ("update", {"changed": "email, neighborhood"})


@pytest.mark.parametrize(
    "wrong",
    [
        {"phone": None},
        {"phone": "  "},
        {"phone": "12"},
        {"secondary_contact_phone": "no es un número"},
        {"email": "sin arroba"},
        {"municipality_divipola": "5001"},
        {"neighborhood": "x" * 121},
        {"document_number": "1"},
        {"given_names": "Otra"},
    ],
)
def test_a_wrong_correction_changes_nothing(
    clinic: tuple[TestClient, Graph], wrong: dict[str, Any]
) -> None:
    client, graph = clinic
    before = client.get(f"/review/patients/{graph.patient_id}").json()
    assert _correct(client, graph, **{"neighborhood": "Laureles", **wrong}).status_code == 422
    assert client.get(f"/review/patients/{graph.patient_id}").json() == before


# ---------------------------------------------------------- authorizations


def test_an_authorization_is_recorded_and_withdrawn(clinic: tuple[TestClient, Graph]) -> None:
    client, graph = clinic
    base = f"/review/patients/{graph.patient_id}/consents"
    given = {
        "purpose": "emergency_contact",
        "channel": "whatsapp",
        "evidence_kind": "written",
        "evidence_ref": "Carpeta 12, folio 3",
        "policy_version": "2026-01",
    }

    assert client.post(base, json=given).status_code == 201
    withdrawn = client.post(f"{base}/withdraw", json={"purpose": "emergency_contact"})

    assert withdrawn.status_code == 200, withdrawn.text
    [consent] = withdrawn.json()
    assert consent["revoked_at"] is not None
    assert consent["evidence_ref"] == "Carpeta 12, folio 3"
    # Nothing is left to withdraw, and her other authorization was not touched.
    again = client.post(f"{base}/withdraw", json={"purpose": "emergency_contact"})
    assert again.status_code == 404
    live = client.get("/review/consents", params={"active_only": True}).json()["items"]
    assert [c["purpose"] for c in live] == ["appointment_messaging"]


def test_nobody_at_the_desk_can_say_a_file_declared_it(clinic: tuple[TestClient, Graph]) -> None:
    client, graph = clinic
    claim = {
        "purpose": "appointment_messaging",
        "channel": "any",
        "evidence_kind": "imported_declaration",
        "policy_version": "v1",
    }
    answer = client.post(f"/review/patients/{graph.patient_id}/consents", json=claim)
    assert answer.status_code == 422, answer.text


async def test_a_deleted_patient_cannot_be_reached_or_changed(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.deleted_at = at(1, 8)
    await session.commit()
    sign_in(client, graph.admin)
    assert _contact(client, graph.patient_id, None).status_code == 404
    assert _correct(client, graph, neighborhood="Laureles").status_code == 404
