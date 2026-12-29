"""What the clinic's administrator sets, and how far its setup has got."""

from __future__ import annotations

import asyncio
import threading
from datetime import date, datetime, time
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.models import AccessLogEntry
from src.core.timezones import BOGOTA
from src.identity.models import Consent
from src.registry.models import Clinic, Doctor
from src.scheduling.models import AvailabilityRule
from tests.integration.factories import (
    Graph,
    appointment,
    at,
    commit,
    create_graph,
    sign_in,
    sign_in_account,
)


@pytest.fixture
async def clinic(session: AsyncSession, client: TestClient) -> tuple[TestClient, Graph]:
    graph = await create_graph(session)
    await commit(session, graph)
    return sign_in(client, graph.admin), graph


def _wanted(graph: Graph, **changes: Any) -> dict[str, Any]:
    return {
        "phone": "300 555 0101",
        "locations": [{"id": str(graph.location_id), "address": "Carrera 7 # 80-12"}],
        "arrive_minutes_early": 15,
        "sms_enabled": True,
        "export_second_approver": False,
        **changes,
    }


async def _settings(session: AsyncSession, graph: Graph) -> dict[str, Any]:
    await commit(session, graph)
    row = await session.get_one(Clinic, graph.clinic_id, populate_existing=True)
    return dict(row.settings or {})


async def test_the_administrator_changes_what_the_clinic_has_set(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    before = client.get("/review/settings").json()
    assert (before["phone"], before["arrive_minutes_early"]) == (None, 30)
    assert (before["sms_enabled"], before["active_admins"]) == (False, 1)

    saved = client.put("/review/settings", json=_wanted(graph))
    assert saved.status_code == 200, saved.text
    after = client.get("/review/settings").json()
    assert after == saved.json()
    assert after["phone"] == "+573005550101"
    assert after["locations"][0]["address"] == "Carrera 7 # 80-12"
    assert (after["arrive_minutes_early"], after["sms_enabled"]) == (15, True)

    # Saving the same thing again changes nothing, so it is not an entry.
    assert client.put("/review/settings", json=_wanted(graph)).status_code == 200
    await commit(session, graph)
    [entry] = await session.scalars(
        select(AccessLogEntry).where(AccessLogEntry.resource == "clinic_settings")
    )
    assert entry.actor_id == str(graph.admin.id)
    assert entry.detail == {"changed": "phone, locations, arrive_minutes_early, sms_enabled"}


@pytest.mark.parametrize(
    ("change", "answer"),
    [
        ({"phone": ""}, 422),
        ({"phone": "123"}, 422),
        ({"arrive_minutes_early": 181}, 422),
        ({"arrive_minutes_early": -1}, 422),
        ({"locations": [{"id": None, "address": "  a "}]}, 422),
        # The clinic has one administrator, so nobody could ever approve an export.
        ({"export_second_approver": True}, 409),
    ],
)
async def test_a_setting_that_cannot_work_is_refused(
    clinic: tuple[TestClient, Graph], session: AsyncSession, change: dict[str, Any], answer: int
) -> None:
    client, graph = clinic
    for place in change.get("locations", []):
        place["id"] = str(graph.location_id)
    refused = client.put("/review/settings", json=_wanted(graph, **change))
    assert refused.status_code == answer, refused.text
    assert await _settings(session, graph) == {}


async def test_a_second_approver_needs_a_second_administrator(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    await sign_in_account(session, graph.clinic_id, full_name="Otra Administradora")
    await commit(session, graph)
    saved = client.put("/review/settings", json=_wanted(graph, export_second_approver=True))
    assert saved.status_code == 200, saved.text
    assert (await _settings(session, graph))["export_second_approver"] is True
    # Only the operator takes it off: here, one person could, export alone, and put it back.
    refused = client.put("/review/settings", json=_wanted(graph))
    assert refused.status_code == 409, refused.text
    assert (await _settings(session, graph))["export_second_approver"] is True


async def test_another_clinics_address_cannot_be_changed(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic
    other = await create_graph(session, name="Otra Clínica")
    await commit(session, graph)
    theirs = [{"id": str(other.location_id), "address": "Dirección cambiada"}]
    refused = client.put("/review/settings", json=_wanted(graph, locations=theirs))
    assert refused.status_code == 404, refused.text
    assert await _settings(session, graph) == {}


async def test_saving_keeps_what_somebody_else_changed_meanwhile(
    clinic: tuple[TestClient, Graph], session: AsyncSession, owner_connection: psycopg.Connection
) -> None:
    """The clinic's settings are one value. Read, changed and written without holding the row,
    a save would put back what the operator had just replaced."""
    client, graph = clinic
    answers: list[int] = []

    def save() -> None:
        answers.append(client.put("/review/settings", json=_wanted(graph)).status_code)

    saving = threading.Thread(target=save)
    with owner_connection.transaction():
        owner_connection.execute(
            "UPDATE app.clinics SET settings = %s WHERE id = %s",
            ('{"confirmation_note": "Traiga su orden."}', graph.clinic_id),
        )
        saving.start()
        for _ in range(100):
            waiting = owner_connection.execute(
                "SELECT count(*) FROM pg_locks WHERE NOT granted"
            ).fetchone()
            if waiting and waiting[0]:
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("the save did not wait for the row")
    saving.join(timeout=20)
    assert answers == [200]
    stored = await _settings(session, graph)
    assert stored["confirmation_note"] == "Traiga su orden."
    assert stored["public_phone_e164"] == "+573005550101"


async def test_the_setup_says_what_is_missing_and_then_that_nothing_is(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = clinic

    def steps() -> dict[str, dict[str, Any]]:
        answer = client.get("/review/onboarding-status")
        assert answer.status_code == 200, answer.text
        return {step["key"]: step for step in answer.json()["steps"]}

    session.add(appointment(graph, at(5, 9)))
    # Neither may count as missing hours: one no longer works here, and the other's ended.
    session.add(
        Doctor(clinic_id=graph.clinic_id, full_name="Se Fue", specialty="Pediatría", active=False)
    )
    session.add(
        AvailabilityRule(
            clinic_id=graph.clinic_id,
            doctor_id=graph.doctor_id,
            location_id=graph.location_id,
            weekday=0,
            start_time=time(8, 0),
            end_time=time(12, 0),
            valid_from=date(2020, 1, 1),
            valid_until=date(2020, 12, 31),
        )
    )
    await commit(session, graph)
    found = steps()
    assert [key for key, step in found.items() if not step["done"]] == [
        "phone",
        "whatsapp",
        "hours",
        "authorizations",
    ]
    assert found["hours"]["count"] == 1
    assert found["authorizations"]["count"] == 1
    assert "1 paciente con cita próxima sin autorización" in found["authorizations"]["detail_es"]

    row = await session.get_one(Clinic, graph.clinic_id)
    row.settings = {"public_phone_e164": "+573005550101", "whatsapp_phone_number_id": "1234567890"}
    session.add(
        AvailabilityRule(
            clinic_id=graph.clinic_id,
            doctor_id=graph.doctor_id,
            location_id=graph.location_id,
            weekday=1,
            start_time=time(8, 0),
            end_time=time(12, 0),
            valid_from=date(2020, 1, 1),
        )
    )
    session.add(
        Consent(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            purpose="appointment_messaging",
            channel="whatsapp",
            granted_at=datetime(2020, 1, 1, tzinfo=BOGOTA),
            evidence_kind="written",
            policy_version="v1",
        )
    )
    await commit(session, graph)
    assert [key for key, step in steps().items() if not step["done"]] == []


async def test_the_setup_lists_the_imports_with_who_made_them(
    clinic: tuple[TestClient, Graph],
) -> None:
    client, _ = clinic
    file = (
        b"TIPO DOC;IDENTIFICACION;NOMBRES;APELLIDOS;CELULAR\nCC;1088880009;Ana;Perez;3154440001\n"
    )
    base = "/onboarding/uploads"
    upload = client.post(base, files={"file": ("pacientes.csv", file)}).json()["session_id"]
    assert client.post(f"{base}/{upload}/validate").status_code == 200
    [run] = client.get("/review/onboarding-status").json()["imports"]
    assert (run["filename"], run["started_by_name"]) == ("pacientes.csv", "Laura Admin")
    assert (run["rows_total"], run["rows_valid"], run["rows_invalid"]) == (1, 1, 0)


async def test_only_an_administrator_reads_or_changes_them(
    clinic: tuple[TestClient, Graph],
) -> None:
    client, graph = clinic
    sign_in(client, graph.staff)
    assert client.get("/review/settings").status_code == 403
    assert client.get("/review/onboarding-status").status_code == 403
    assert client.put("/review/settings", json=_wanted(graph)).status_code == 403


# ------------------------------------------- a dated change to a doctor's hours (point 20)


async def test_a_day_off_takes_the_doctors_times_away_and_counts_what_was_booked(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    from src.scheduling.models import AvailabilityException

    client, graph = clinic
    answer = client.post(
        f"/review/doctors/{graph.doctor_id}/exceptions",
        json={"on_date": "2027-02-10", "kind": "unavailable"},
    )
    assert answer.status_code == 201, answer.text
    assert answer.json()["appointments_on_that_day"] == 0
    await commit(session, graph)
    stored = await session.get_one(AvailabilityException, answer.json()["id"])
    assert (stored.on_date, stored.start_time) == (date(2027, 2, 10), None)
    entry = await session.scalar(
        select(AccessLogEntry).where(AccessLogEntry.resource == "availability_exceptions")
    )
    assert entry is not None and entry.resource_id == answer.json()["id"]


@pytest.mark.parametrize(
    "body",
    [
        {"on_date": "2027-02-10", "kind": "extra_hours"},  # extra hours need their hours
        {"on_date": "2027-02-10", "kind": "unavailable", "start_time": "09:00"},  # one of two
        {
            "on_date": "2027-02-10",
            "kind": "extra_hours",
            "start_time": "12:00",
            "end_time": "09:00",
        },
    ],
)
def test_an_exception_that_cannot_be_kept_is_refused_in_spanish(
    clinic: tuple[TestClient, Graph], body: dict[str, Any]
) -> None:
    client, graph = clinic
    answer = client.post(f"/review/doctors/{graph.doctor_id}/exceptions", json=body)
    assert answer.status_code == 422
    assert "hora de inicio" in answer.text


async def test_another_clinics_doctor_gets_no_exception(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, _ = clinic
    other = await create_graph(session, name="Clínica Vecina")
    await session.commit()
    answer = client.post(
        f"/review/doctors/{other.doctor_id}/exceptions",
        json={"on_date": "2027-02-10", "kind": "unavailable"},
    )
    assert answer.status_code == 404
