"""The controlled export of patients' data in full (ADR-13), rule by rule.

M5's exit criterion: an unmasked export is impossible without step-up and a justification,
every export leaves its entries, and a link expires and cannot be used twice.
"""

from __future__ import annotations

import asyncio
import csv
import datetime as dt
import hashlib
import io
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import openpyxl
import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts import passwords, totp
from src.accounts.models import User
from src.accounts.service import CurrentUser
from src.api.review import data_exports, live
from src.audit.models import AccessLogEntry
from src.core.crypto import blind_index, decrypt_bytes
from src.core.db import get_sessionmaker
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.exports import service as exports
from src.exports.models import DataExport, ExportStatus
from src.registry.models import Clinic, DocumentType, Patient
from src.scheduling.models import AppointmentStatus
from tests.integration.factories import (
    DOCUMENT,
    PHONE,
    Account,
    Graph,
    appointment,
    at,
    commit,
    create_graph,
    sign_in,
    sign_in_account,
)

PASSWORD = "una frase larga con ñ"
WHY = "La paciente pide su historia de citas para cambiar de clínica."
ROUTE = "/review/exports"

type Prove = Callable[[Account], Awaitable[dict[str, str]]]


@pytest.fixture(scope="module")
def password_hash() -> str:
    return passwords._hash(PASSWORD)


@pytest.fixture
async def clinic(session: AsyncSession, client: TestClient) -> tuple[TestClient, Graph]:
    graph = await create_graph(session)
    session.add(appointment(graph, at(10, 9)))
    await commit(session, graph)
    return sign_in(client, graph.admin), graph


@pytest.fixture
def prove(session: AsyncSession, password_hash: str) -> Prove:
    """The password and a fresh code of an account, as its owner would type them."""

    async def _prove(account: Account) -> dict[str, str]:
        user = await session.get_one(User, account.id, populate_existing=True)
        user.password_hash = password_hash
        user.totp_secret = user.totp_secret or totp.new_secret()
        # A code is good once, which test_accounts.py and one test below are about.
        user.totp_last_step = None
        secret = user.totp_secret
        await session.commit()
        await apply_clinic_scope(session, ClinicScope(clinic_id=account.clinic_id))
        now = int(dt.datetime.now(dt.UTC).timestamp())
        return {"password": PASSWORD, "code": totp._totp(secret).generate(now).decode()}

    return _prove


def _wanted(proof: dict[str, str], **change: Any) -> dict[str, Any]:
    return {
        **proof,
        "starts_on": at(10, 0).date().isoformat(),
        "ends_on": at(12, 0).date().isoformat(),
        "format": "xlsx",
        "reason_code": "patient_request",
        "justification": WHY,
        "ticket_reference": "PQR-2027-014",
        **change,
    }


async def _exports(session: AsyncSession) -> list[DataExport]:
    return list(
        await session.scalars(
            select(DataExport)
            .order_by(DataExport.requested_at)
            .execution_options(populate_existing=True)
        )
    )


async def _entries(session: AsyncSession, *actions: str) -> list[AccessLogEntry]:
    found = await session.scalars(
        select(AccessLogEntry).where(AccessLogEntry.action.in_(actions)).order_by(AccessLogEntry.id)
    )
    return list(found)


def _link(client: TestClient, export_id: str) -> str:
    answer = client.post(f"{ROUTE}/{export_id}/link")
    assert answer.status_code == 200, answer.text
    token: str = answer.json()["token"]
    return token


def _download(client: TestClient, export_id: str, token: str) -> Response:
    return client.get(f"{ROUTE}/{export_id}/download", params={"token": token})


# ------------------------------------------------------- nothing goes out without
async def test_there_is_no_export_without_the_password_and_a_code(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    proof = await prove(graph.admin)
    wrong_code = "000000" if proof["code"] != "000000" else "111111"
    for proven, expected in (
        ({}, 422),
        ({"password": PASSWORD}, 422),
        ({"code": proof["code"]}, 422),
        ({**proof, "password": "otra frase larga"}, 403),
        ({**proof, "code": wrong_code}, 403),
    ):
        refused = client.post(ROUTE, json=_wanted(proven))
        assert refused.status_code == expected, (proven.keys(), refused.text)
    assert await _exports(session) == []
    refusals = await _entries(session, "export_request")
    assert [entry.outcome for entry in refusals] == ["denied", "denied"]
    assert {entry.actor_id for entry in refusals} == {str(graph.admin.id)}

    # Guessing here locks the account like guessing at the door does.
    for _ in range(3):
        client.post(ROUTE, json=_wanted({**proof, "code": wrong_code}))
    assert client.post(ROUTE, json=_wanted(proof)).status_code == 403


async def test_a_code_serves_for_one_export(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    proof = await prove(graph.admin)
    assert client.post(ROUTE, json=_wanted(proof)).status_code == 201
    assert client.post(ROUTE, json=_wanted(proof)).status_code == 403
    assert len(await _exports(session)) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"justification": None},
        {"justification": "   porque sí        "},
        {"ticket_reference": "  "},
        {"reason_code": "curiosidad"},
        {"starts_on": "2027-02-02", "ends_on": "2027-02-01"},
        {"ends_on": "9999-12-31"},
        {"format": "pdf"},
    ],
    ids=lambda change: " ".join(change),
)
async def test_there_is_no_export_without_a_reason_and_a_range(
    clinic: tuple[TestClient, Graph],
    session: AsyncSession,
    prove: Prove,
    change: dict[str, Any],
) -> None:
    client, graph = clinic
    refused = client.post(ROUTE, json=_wanted(await prove(graph.admin), **change))
    assert refused.status_code == 422, refused.text
    # The answer says what is wrong and never repeats what was typed.
    assert PASSWORD not in refused.text
    assert await _exports(session) == []


async def test_reception_has_no_part_in_it(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    proof = await prove(graph.staff)
    sign_in(client, graph.staff)
    for answer in (
        client.get(ROUTE),
        client.post(ROUTE, json=_wanted(proof)),
        client.post(f"{ROUTE}/{made}/approve", json=proof),
        client.post(f"{ROUTE}/{made}/reject"),
        client.post(f"{ROUTE}/{made}/link"),
        _download(client, made, "t" * 43),
        client.get("/review/audit-log/export"),
    ):
        assert answer.status_code == 403, answer.request.url
    assert len(await _exports(session)) == 1


# --------------------------------------------------------------------- the file
async def _a_varied_clinic(session: AsyncSession, graph: Graph) -> None:
    """Who should be in the file for days 10 to 12, and everybody who should not."""

    def patient(given: str, document: str, **more: Any) -> Patient:
        return Patient(
            clinic_id=graph.clinic_id,
            document_type=more.pop("document_type", DocumentType.CC),
            document_number=document,
            document_number_bidx=blind_index(document),
            given_names=given,
            family_names=more.pop("family_names", "Rojas"),
            **more,
        )

    today = dt.datetime.now(BOGOTA).date()
    # Today, 18 years ago (28 February for a 29th). Clamping every day to the 28th made the
    # "child" already 18 whenever the suite ran on the 29th to the 31st of a month.
    leap_day = (today.month, today.day) == (2, 29)
    turns_18 = today.replace(year=today.year - 18, day=28 if leap_day else today.day)
    child = patient(
        "Zoe",
        "1122334455",
        document_type=DocumentType.TI,
        birth_date=turns_18 + dt.timedelta(days=1),
        email="=1+1@example.com",
    )
    grown = patient("Bruno", "1122334456", birth_date=turns_18 - dt.timedelta(days=1))
    held = patient("Solo Reservó", "1122334457")
    early = patient("Un Minuto Antes", "1122334458")
    late = patient("Un Día Después", "1122334459")
    gone = patient("Suprimida", "1122334460", deleted_at=dt.datetime.now(dt.UTC))
    session.add_all([child, grown, held, early, late, gone])
    await session.flush()
    soon = dt.datetime.now(dt.UTC) + dt.timedelta(minutes=10)
    hold, cancelled = AppointmentStatus.HOLD, AppointmentStatus.CANCELLED
    session.add_all(
        [
            appointment(graph, at(12, 15), status=cancelled),
            appointment(graph, at(10, 0), patient_id=child.id),
            appointment(graph, at(12, 23, 40), patient_id=grown.id),
            appointment(graph, at(11, 9), patient_id=held.id, status=hold, expires_at=soon),
            appointment(graph, at(9, 23, 40), patient_id=early.id),
            appointment(graph, at(13, 0), patient_id=late.id),
            appointment(graph, at(11, 10), patient_id=gone.id),
        ]
    )
    await commit(session, graph)


def _expected(phone: str, email: str) -> list[list[str]]:
    day = {number: at(number, 0).date().isoformat() for number in (10, 12)}
    return [
        [
            "Ana Gómez Ruiz",
            "CC",
            DOCUMENT,
            phone,
            "ana.gomez@example.com",
            "Sin fecha de nacimiento",
            f"{day[10]} 09:00 agendada; {day[12]} 15:00 cancelada",
        ],
        ["Bruno Rojas", "CC", "1122334456", "", "", "No", f"{day[12]} 23:40 agendada"],
        ["Zoe Rojas", "TI", "1122334455", "", email, "Sí", f"{day[10]} 00:00 agendada"],
    ]


async def test_the_file_has_the_full_data_of_who_has_an_appointment_in_those_days(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    await _a_varied_clinic(session, graph)
    asked = client.post(ROUTE, json=_wanted(await prove(graph.admin)))
    assert asked.status_code == 201, asked.text
    assert (asked.json()["status"], asked.json()["mine"]) == ("approved", True)

    [listed] = client.get(ROUTE).json()["items"]
    assert (listed["status"], listed["row_count"]) == ("ready", 3)
    assert (listed["requested_by_name"], listed["justification"]) == ("Laura Admin", WHY)
    answer = _download(client, listed["id"], _link(client, listed["id"]))
    assert answer.status_code == 200, answer.text
    assert answer.headers["cache-control"] == "no-store"
    assert listed["id"] not in answer.headers["content-disposition"]
    assert hashlib.sha256(answer.content).hexdigest() == listed["sha256"]

    book = openpyxl.load_workbook(io.BytesIO(answer.content))
    heading, *rows = book["Pacientes"].iter_rows(values_only=True)
    assert heading == exports.HEADINGS
    # openpyxl reads an empty cell as None.
    assert [[cell or "" for cell in row] for row in rows] == _expected(PHONE, "=1+1@example.com")
    assert all(cell.data_type != "f" for row in book["Pacientes"] for cell in row)
    cover = dict(row for row in book["Exportación"].iter_rows(values_only=True))
    assert (cover["Clínica"], cover["Solicitada por"]) == ("Clínica Prueba", "Laura Admin")
    assert (cover["Motivo"], cover["Referencia"]) == ("Solicitud del paciente", "PQR-2027-014")
    assert (cover["Justificación"], cover["Pacientes"]) == (WHY, 3)


async def test_a_csv_keeps_a_phone_and_disarms_a_formula(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    await _a_varied_clinic(session, graph)
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin), format="csv")).json()["id"]
    answer = _download(client, made, _link(client, made))
    text = answer.content.decode("utf-8-sig")
    heading, *rows = csv.reader(io.StringIO(text), delimiter=";")
    assert tuple(heading) == exports.HEADINGS
    assert rows == _expected(PHONE, "'=1+1@example.com")


async def test_the_file_is_kept_encrypted_and_only_until_it_is_taken(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin), format="csv")).json()["id"]
    [kept] = await _exports(session)
    assert kept.content is not None
    assert DOCUMENT.encode() not in kept.content
    assert DOCUMENT.encode() in decrypt_bytes(kept.content)
    token = _link(client, made)
    await commit(session, graph)
    [kept] = await _exports(session)
    assert token.encode() not in (kept.link_token_hash or b"")
    assert _download(client, made, token).status_code == 200
    await commit(session, graph)
    [kept] = await _exports(session)
    assert (kept.status, kept.content, kept.link_token_hash) == (
        ExportStatus.DOWNLOADED,
        None,
        None,
    )


async def test_every_step_and_every_patient_is_in_the_log(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    await _a_varied_clinic(session, graph)
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    _download(client, made, _link(client, made))
    await commit(session, graph)

    [link] = [entry for entry in await _entries(session, "read") if entry.resource_id == made]
    assert (link.resource, link.actor_id) == ("data_exports", str(graph.admin.id))
    steps = await _entries(session, "export_request", "export_generate", "export_download")
    admin = str(graph.admin.id)
    assert [(entry.action, entry.actor_id, entry.resource_id) for entry in steps] == [
        ("export_request", admin, made),
        ("export_generate", "exports", made),
        ("export_download", admin, made),
    ]
    [export] = await _exports(session)
    assert steps[-1].detail == {
        "reason_code": "patient_request",
        "ticket_reference": "PQR-2027-014",
        "starts_on": export.starts_on.isoformat(),
        "ends_on": export.ends_on.isoformat(),
        "format": "xlsx",
        "requested_by": admin,
        "second_approver": None,
        "row_count": 3,
        "sha256": export.sha256,
    }
    # Free text that may name somebody, in a log that can never be corrected.
    assert not [entry for entry in steps if WHY in str(entry.detail)]

    given = await _entries(session, "disclose")
    names = {patient.id: patient.given_names for patient in await session.scalars(select(Patient))}
    assert sorted(names[entry.patient_id] for entry in given if entry.patient_id) == [
        "Ana",
        "Bruno",
        "Zoe",
    ]
    assert {entry.clinic_id for entry in given} == {graph.clinic_id}
    assert all(
        entry.detail == {"export": made, "requested_by": admin}
        and entry.fields_disclosed == list(exports.FIELDS)
        for entry in given
    )
    assert max(entry.id for entry in given) < steps[1].id


# --------------------------------------------------------------------- the link
async def test_a_link_works_once_and_a_new_one_replaces_it(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    assert _download(client, made, "inventado" * 5).status_code == 410
    first, second = _link(client, made), _link(client, made)
    assert _download(client, made, first).status_code == 410
    assert _download(client, made, second).status_code == 200
    again = _download(client, made, second)
    assert again.status_code == 410
    assert DOCUMENT.encode() not in again.content
    assert client.post(f"{ROUTE}/{made}/link").status_code == 409
    outcomes = [entry.outcome for entry in await _entries(session, "export_download")]
    assert outcomes == ["denied", "denied", None, "denied"]


async def test_a_link_lasts_fifteen_minutes_and_the_file_a_day(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    before = dt.datetime.now(dt.UTC)
    given = client.post(f"{ROUTE}/{made}/link").json()
    lasts = dt.datetime.fromisoformat(given["expires_at"]) - before
    assert dt.timedelta(minutes=14) < lasts < dt.timedelta(minutes=16)

    async def later(**values: Any) -> None:
        await session.execute(update(DataExport).values(**values))
        await commit(session, graph)

    past = before - dt.timedelta(seconds=1)
    await later(link_expires_at=past)
    assert _download(client, made, given["token"]).status_code == 410
    token = _link(client, made)
    [export] = await _exports(session)
    assert export.expires_at is not None
    assert dt.timedelta(hours=23) < export.expires_at - before < dt.timedelta(hours=25)
    await later(expires_at=past)
    assert _download(client, made, token).status_code == 410
    await commit(session, graph)
    [export] = await _exports(session)
    assert (export.status, export.content) == (ExportStatus.EXPIRED, None)


async def test_two_downloads_at_once_get_one_file(
    clinic: tuple[TestClient, Graph],
    session: AsyncSession,
    prove: Prove,
    staff_context: object,
) -> None:
    client, graph = clinic
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    token = _link(client, made)
    admin = await session.get_one(User, graph.admin.id)
    who = CurrentUser(
        id=admin.id,
        clinic_id=admin.clinic_id,
        full_name=admin.full_name,
        role=admin.role,
        session_id=uuid.uuid4(),
        expires_at=dt.datetime.now(dt.UTC),
    )

    async def take() -> object:
        async with get_sessionmaker()() as own, own.begin():
            await apply_clinic_scope(own, ClinicScope(clinic_id=graph.clinic_id))
            now = dt.datetime.now(dt.UTC)
            return await exports.take(own, who, uuid.UUID(made), token, now=now)

    taken = await asyncio.gather(*(take() for _ in range(4)))
    assert [file is None for file in taken].count(False) == 1


async def test_only_whoever_asked_may_take_it(
    clinic: tuple[TestClient, Graph], session: AsyncSession, prove: Prove
) -> None:
    client, graph = clinic
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    token = _link(client, made)
    colleague = await sign_in_account(session, graph.clinic_id, full_name="Otra Admin")
    elsewhere = await create_graph(session, name="Otra Clínica")
    await commit(session, graph)

    sign_in(client, colleague)
    assert _download(client, made, token).status_code == 403
    assert client.post(f"{ROUTE}/{made}/link").status_code == 403
    [seen] = client.get(ROUTE).json()["items"]
    assert (seen["mine"], seen["can_decide"]) == (False, False)
    assert token not in str(seen)
    denied = await _entries(session, "export_download")
    assert [(entry.outcome, entry.actor_id) for entry in denied] == [
        ("denied", str(colleague.id))
    ] * 2

    sign_in(client, elsewhere.admin)
    assert client.get(ROUTE).json()["items"] == []
    assert _download(client, made, token).status_code == 404
    assert client.post(f"{ROUTE}/{made}/link").status_code == 404
    assert _download(sign_in(client, graph.admin), made, token).status_code == 200


# ------------------------------------------------------------ a second administrator
@pytest.fixture
async def guarded(
    clinic: tuple[TestClient, Graph], session: AsyncSession
) -> tuple[TestClient, Graph, Account]:
    """The same clinic, asking for a second administrator, and that person."""
    client, graph = clinic
    row = await session.get_one(Clinic, graph.clinic_id)
    row.settings = {**(row.settings or {}), "export_second_approver": True}
    other = await sign_in_account(session, graph.clinic_id, full_name="Otra Admin")
    await commit(session, graph)
    return client, graph, other


async def test_a_second_administrator_approves_with_their_own_proof(
    guarded: tuple[TestClient, Graph, Account], session: AsyncSession, prove: Prove
) -> None:
    client, graph, other = guarded
    asked = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()
    made, path = asked["id"], f"{ROUTE}/{asked['id']}"
    assert (asked["status"], asked["can_decide"]) == ("pending_approval", False)
    assert client.post(f"{path}/link").status_code == 409, "nothing to take yet"
    own = client.post(f"{path}/approve", json=await prove(graph.admin))
    assert own.status_code == 403
    assert client.post(f"{path}/reject").status_code == 403

    proof = await prove(other)
    sign_in(client, other)
    assert client.get(ROUTE).json()["items"][0]["can_decide"] is True
    wrong = client.post(f"{path}/approve", json={**proof, "password": "otra frase larga"})
    assert wrong.status_code == 403
    [export] = await _exports(session)
    assert (export.status, export.content) == (ExportStatus.PENDING_APPROVAL, None)

    approved = client.post(f"{path}/approve", json=proof)
    assert approved.status_code == 200, approved.text
    assert approved.json()["decided_by_name"] == "Otra Admin"
    assert client.post(f"{path}/approve", json=await prove(other)).status_code == 409
    assert client.post(f"{path}/reject").status_code == 409
    # Approving is not taking.
    assert client.post(f"{path}/link").status_code == 403
    sign_in(client, graph.admin)
    assert _download(client, made, _link(client, made)).status_code == 200

    await commit(session, graph)
    decided = await _entries(session, "export_approve")
    assert [(entry.outcome, entry.actor_id) for entry in decided] == [
        ("denied", str(graph.admin.id)),
        ("denied", str(other.id)),
        (None, str(other.id)),
    ]
    taken = (await _entries(session, "export_download"))[-1]
    assert taken.detail is not None
    assert taken.detail["second_approver"] == str(other.id)


async def test_an_access_newer_than_the_request_cannot_approve_it(
    guarded: tuple[TestClient, Graph, Account], session: AsyncSession, prove: Prove
) -> None:
    """Or one administrator would reset the other's account, open it with the link they are
    given, and approve their own request."""
    client, graph, other = guarded
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    [export] = await _exports(session)
    asked = export.requested_at
    for confirmed in (None, asked + dt.timedelta(minutes=5), asked - dt.timedelta(days=2)):
        proof = await prove(other)
        (await session.get_one(User, other.id)).totp_confirmed_at = confirmed
        await commit(session, graph)
        refused = sign_in(client, other).post(f"{ROUTE}/{made}/approve", json=proof)
        assert refused.status_code == 403, confirmed
        assert "menos de tres días" in refused.json()["detail"]
    [export] = await _exports(session)
    assert (export.status, export.content) == (ExportStatus.PENDING_APPROVAL, None)
    outcomes = [entry.outcome for entry in await _entries(session, "export_approve")]
    assert outcomes == ["denied"] * 3


async def test_a_code_is_used_up_even_when_the_answer_is_no(
    guarded: tuple[TestClient, Graph, Account], session: AsyncSession, prove: Prove
) -> None:
    client, graph, other = guarded
    (await session.get_one(User, other.id)).disabled_at = dt.datetime.now(dt.UTC)
    await commit(session, graph)
    body = _wanted(await prove(graph.admin))
    answers = [client.post(ROUTE, json=body).status_code for _ in range(2)]
    assert answers == [409, 403]


async def test_a_rejected_request_never_becomes_a_file(
    guarded: tuple[TestClient, Graph, Account], session: AsyncSession, prove: Prove
) -> None:
    client, graph, other = guarded
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    sign_in(client, other)
    assert client.post(f"{ROUTE}/{made}/reject").json()["status"] == "rejected"
    await exports.generate(graph.clinic_id, uuid.UUID(made))
    await exports.generate_waiting(now=dt.datetime.now(dt.UTC))
    await commit(session, graph)
    [export] = await _exports(session)
    assert (export.status, export.content) == (ExportStatus.REJECTED, None)
    assert await _entries(session, "disclose") == []
    [entry] = await _entries(session, "export_reject")
    assert (entry.resource_id, entry.actor_id) == (made, str(other.id))


async def test_a_request_nobody_could_approve_is_refused_at_once(
    guarded: tuple[TestClient, Graph, Account], session: AsyncSession, prove: Prove
) -> None:
    client, graph, other = guarded
    (await session.get_one(User, other.id)).disabled_at = dt.datetime.now(dt.UTC)
    await commit(session, graph)
    refused = client.post(ROUTE, json=_wanted(await prove(graph.admin)))
    assert refused.status_code == 409
    assert "otra cuenta de administración" in refused.json()["detail"]


async def test_a_request_nobody_approves_lapses_in_a_week(
    guarded: tuple[TestClient, Graph, Account], session: AsyncSession, prove: Prove
) -> None:
    client, graph, other = guarded
    made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    now = dt.datetime.now(dt.UTC)
    await exports.generate_waiting(now=now + dt.timedelta(days=6, hours=23))
    await commit(session, graph)
    assert [export.status for export in await _exports(session)] == ["pending_approval"]
    await exports.generate_waiting(now=now + dt.timedelta(days=7, minutes=1))
    await commit(session, graph)
    assert [export.status for export in await _exports(session)] == ["expired"]
    proof = await prove(other)
    answer = sign_in(client, other).post(f"{ROUTE}/{made}/approve", json=proof)
    assert answer.status_code == 409


# ------------------------------------------------------------------ made afterwards
async def test_the_worker_makes_what_a_restart_left_behind(
    clinic: tuple[TestClient, Graph],
    session: AsyncSession,
    prove: Prove,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, graph = clinic

    async def stopped(*_: object) -> None:
        return None

    with monkeypatch.context() as api_stops:
        api_stops.setattr(exports, "generate", stopped)
        made = client.post(ROUTE, json=_wanted(await prove(graph.admin))).json()["id"]
    [export] = await _exports(session)
    assert export.status is ExportStatus.APPROVED
    # Two workers at once make one file.
    now = dt.datetime.now(dt.UTC)
    await asyncio.gather(*(exports.generate_waiting(now=now) for _ in range(3)))
    await commit(session, graph)
    assert [entry.resource_id for entry in await _entries(session, "export_generate")] == [made]
    assert len(await _entries(session, "disclose")) == 1
    assert _download(client, made, _link(client, made)).status_code == 200


async def test_the_open_screens_are_told_once_the_file_is_there(
    clinic: tuple[TestClient, Graph],
    session: AsyncSession,
    prove: Prove,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The list said "preparing" for up to 45 seconds about a file made in one."""
    client, graph = clinic
    happened: list[object] = []
    make = exports.generate

    async def making(clinic_id: uuid.UUID, export_id: uuid.UUID) -> None:
        await make(clinic_id, export_id)
        happened.append("made")

    monkeypatch.setattr(exports, "generate", making)
    monkeypatch.setattr(data_exports, "notify", lambda *told: happened.append(told))
    client.post(ROUTE, json=_wanted(await prove(graph.admin)))
    assert happened == ["made", (graph.clinic_id, live.TOPIC_EXPORTS)]


async def test_a_file_that_cannot_be_made_says_so_without_quoting_anybody(
    clinic: tuple[TestClient, Graph],
    session: AsyncSession,
    prove: Prove,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, graph = clinic

    def broken(*_: object) -> bytes:
        raise ValueError(f"no se pudo escribir {DOCUMENT}")

    monkeypatch.setattr(exports, "to_xlsx", broken)
    client.post(ROUTE, json=_wanted(await prove(graph.admin)))
    [listed] = client.get(ROUTE).json()["items"]
    assert (listed["status"], DOCUMENT in str(listed)) == ("failed", False)
    await commit(session, graph)
    [export] = await _exports(session)
    assert (export.failure, export.content) == ("ValueError", None)
    assert await _entries(session, "export_generate") == []


def test_every_state_of_an_appointment_has_a_name() -> None:
    assert set(exports.STATUS_ES) == set(AppointmentStatus) - {AppointmentStatus.HOLD}
    assert set(exports.REASON_ES) == set(exports.ExportReason)
