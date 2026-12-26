"""Deleting a patient: who may, what refuses it, and everything it has to reach.

A patient who is deleted but still holds a room, still gets a message or is still recognised by
the agent is worse than one who was not, because nobody can see them any more.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import Range
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.models import AccessLogEntry
from src.core.timezones import BOGOTA
from src.documents import service as documents
from src.documents.models import Document, DocumentKind
from src.identity.models import Consent, ConsentPurpose, PhoneBinding
from src.registry import repository as registry
from src.registry.models import Doctor, Patient, PatientDeletionReason
from src.scheduling.models import Appointment, AppointmentStatus, Escalation, EscalationReason
from src.surgical.models import OperatingRoom, Surgery, SurgeryPriority, SurgeryStatus
from src.wellness.models import WellnessCheckin, WellnessStatus
from tests.integration.factories import (
    DOCUMENT,
    Graph,
    add_patient_records,
    appointment,
    at,
    commit,
    create_graph,
    grant,
    sign_in,
)

WHY = {"reason": "suppression_request", "erase_scans": "true"}


@pytest.fixture
async def graph(session: AsyncSession, client: TestClient) -> Graph:
    graph = await create_graph(session, hours=True)
    await commit(session, graph)
    sign_in(client, graph.admin)
    return graph


def _path(graph: Graph) -> str:
    return f"/review/patients/{graph.patient_id}"


def _surgery(graph: Graph, **more: object) -> Surgery:
    return Surgery(
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        surgeon_id=graph.doctor_id,
        specialty="Ortopedia",
        priority=SurgeryPriority.ROUTINE,
        **more,
    )


async def _scan(session: AsyncSession, graph: Graph, patient_id: uuid.UUID | None) -> uuid.UUID:
    document = await documents.ingest(
        session,
        clinic_id=graph.clinic_id,
        kind=DocumentKind.TYPED,
        content=b"\x89PNG page",
        authorization_confirmed=True,
    )
    if patient_id:
        await documents.link_to_patient(
            session, clinic_id=graph.clinic_id, document_id=document.id, patient_id=patient_id
        )
    return document.id


async def _entries(session: AsyncSession, graph: Graph) -> list[AccessLogEntry]:
    found = await session.scalars(
        select(AccessLogEntry).where(AccessLogEntry.clinic_id == graph.clinic_id)
    )
    return list(found)


async def test_a_deleted_patient_is_gone(
    session: AsyncSession, client: TestClient, graph: Graph, staff_context: object
) -> None:
    booking_id = await add_patient_records(session, graph)  # also a relative on the same phone
    await grant(session, graph, ConsentPurpose.SENSITIVE_DATA)
    waiting = _surgery(graph)
    checkin = WellnessCheckin(
        clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(6, 9)
    )
    case = Escalation(
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        reason=EscalationReason.WELLNESS_REPLY,
        detail_es="x",
        context={},
    )
    session.add_all([waiting, checkin, case])
    scan, somebody_elses = (
        await _scan(session, graph, graph.patient_id),
        await _scan(session, graph, None),
    )
    waiting_id, checkin_id = waiting.id, checkin.id
    await commit(session, graph)
    assert client.post(f"/review/appointments/{booking_id}/cancel", json={}).status_code == 200
    assert client.get("/review/summary").json()["open_cases"] == 1

    answer = client.delete(_path(graph), params=WHY)
    assert answer.status_code == 204, answer.text

    assert client.get(_path(graph)).status_code == 404
    assert client.get("/review/patients", params={"document_number": DOCUMENT}).json()["total"] == 0
    assert client.get(f"/review/appointments/{booking_id}").status_code == 404
    summary = client.get("/review/summary").json()
    assert summary["open_cases"] == 0  # as empty as the list
    assert summary["row_counts"]["patients"] == 1
    assert client.delete(_path(graph), params=WHY).status_code == 404

    await commit(session, graph)
    assert (
        await session.scalar(select(Surgery.status).where(Surgery.id == waiting_id))
        == SurgeryStatus.CANCELLED
    )
    assert (
        await session.scalar(select(WellnessCheckin.status).where(WellnessCheckin.id == checkin_id))
        == WellnessStatus.CANCELLED
    )
    live = await session.scalar(
        select(func.count())
        .select_from(Consent)
        .where(Consent.patient_id == graph.patient_id, Consent.revoked_at.is_(None))
    )
    assert live == 0
    recognised = await session.scalars(
        select(PhoneBinding.patient_id).where(PhoneBinding.revoked_at.is_(None))
    )
    assert [p == graph.patient_id for p in recognised] == [False]  # the relative still is
    assert list(await session.scalars(select(Document.id))) == [somebody_elses]

    entries = await _entries(session, graph)
    [deleted] = [e for e in entries if (e.action, e.resource) == ("delete", "patients")]
    assert deleted.patient_id == graph.patient_id
    assert deleted.actor_id == str(graph.admin.id)
    assert deleted.detail == {"reason_code": "suppression_request", "scans_erased": True}
    [erased] = [e for e in entries if (e.action, e.resource) == ("delete", "documents")]
    assert erased.resource_id == str(scan)
    assert {(e.action, e.resource) for e in entries} >= {
        ("update", "consents"),
        ("update", "phone_bindings"),
        ("update", "surgeries"),
        ("update", "wellness_checkins"),
    }


async def test_the_scans_are_kept_when_that_is_what_was_asked(
    session: AsyncSession, client: TestClient, graph: Graph, staff_context: object
) -> None:
    await grant(session, graph, ConsentPurpose.SENSITIVE_DATA)
    scan = await _scan(session, graph, graph.patient_id)
    await commit(session, graph)
    kept = {"reason": "duplicate", "erase_scans": "false"}
    assert client.delete(_path(graph), params=kept).status_code == 204

    await commit(session, graph)
    assert list(await session.scalars(select(Document.id))) == [scan]
    assert client.get(f"/documents/{scan}").status_code == 404  # out of sight all the same


async def test_it_has_to_say_why_and_what_happens_to_the_scans(
    client: TestClient, graph: Graph
) -> None:
    for params in ({}, {"reason": "duplicate"}, {"erase_scans": "true"}, {**WHY, "reason": "x"}):
        assert client.delete(_path(graph), params=params).status_code == 422, params
    assert client.get(_path(graph)).status_code == 200


async def test_reception_may_not_and_the_attempt_is_recorded(
    session: AsyncSession, client: TestClient, graph: Graph
) -> None:
    sign_in(client, graph.staff)
    assert client.delete(_path(graph), params=WHY).status_code == 403
    assert client.get(_path(graph)).status_code == 200
    await commit(session, graph)
    assert any(e.outcome == "denied" for e in await _entries(session, graph))


async def test_another_clinics_patient_is_not_found(
    session: AsyncSession, client: TestClient, graph: Graph
) -> None:
    other = await create_graph(session, name="Otra")
    await commit(session, other)
    assert client.delete(_path(other), params=WHY).status_code == 404
    await commit(session, other)
    assert await session.scalar(select(Patient.deleted_at)) is None


@pytest.mark.parametrize("reserved", ["appointment", "surgery"])
async def test_time_still_reserved_refuses_it_and_changes_nothing(
    session: AsyncSession, client: TestClient, graph: Graph, reserved: str
) -> None:
    await grant(session, graph, ConsentPurpose.SENSITIVE_DATA)
    if reserved == "appointment":
        session.add(appointment(graph, at(5, 9)))
    else:
        room = OperatingRoom(clinic_id=graph.clinic_id, name="Quirófano 1")
        other = Doctor(clinic_id=graph.clinic_id, full_name="Ana Ruiz", specialty="Anestesiología")
        session.add_all([room, other])
        await session.flush()
        session.add(
            _surgery(
                graph,
                status=SurgeryStatus.SCHEDULED,
                room_id=room.id,
                anesthesiologist_id=other.id,
                during=Range(at(5, 9), at(5, 11), bounds="[)"),
            )
        )
    await commit(session, graph)

    answer = client.delete(_path(graph), params=WHY)
    assert answer.status_code == 409
    assert "Cancélela primero" in answer.json()["detail"]
    assert client.get(_path(graph)).status_code == 200
    await commit(session, graph)
    assert await session.scalar(select(Consent.revoked_at)) is None
    assert not [e for e in await _entries(session, graph) if e.action == "delete"]


async def test_what_already_happened_and_a_lapsed_hold_do_not_refuse_it(
    session: AsyncSession, client: TestClient, graph: Graph
) -> None:
    now = datetime.now(BOGOTA).replace(second=0, microsecond=0)
    lapsed = appointment(graph, at(5, 9), status=AppointmentStatus.HOLD)
    lapsed.expires_at = now - timedelta(minutes=1)
    session.add_all([appointment(graph, now - timedelta(days=2)), lapsed])
    await commit(session, graph)
    assert client.delete(_path(graph), params=WHY).status_code == 204


async def test_a_booking_made_at_the_same_moment_does_not_survive_it(
    session: AsyncSession, client: TestClient, graph: Graph, staff_context: object
) -> None:
    patient = await registry.lock_patient(
        session, clinic_id=graph.clinic_id, patient_id=graph.patient_id
    )
    assert patient is not None
    await registry.delete_patient(
        session,
        patient,
        reason=PatientDeletionReason.DUPLICATE,
        scans_erased=False,
        now=datetime.now(BOGOTA),
    )
    body = {
        "patient_id": str(graph.patient_id),
        "doctor_id": str(graph.doctor_id),
        "location_id": str(graph.location_id),
        "appointment_type_id": str(graph.appointment_type_id),
        "start": at(5, 9).isoformat(),
    }
    booking = asyncio.create_task(asyncio.to_thread(client.post, "/review/appointments", json=body))
    await asyncio.sleep(1)
    assert not booking.done()  # waiting for the deletion to finish
    await commit(session, graph)
    assert (await booking).status_code == 404
    assert await session.scalar(select(func.count()).select_from(Appointment)) == 0
