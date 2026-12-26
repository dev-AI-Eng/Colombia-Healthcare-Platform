"""The audit log as a file, for whoever audits the clinic.

M5's exit criterion: for the same filters, the file matches `/audit-log` row for row.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

import src
from src.api.review import audit as routes
from src.audit.context import AccessAction, ActorKind
from src.audit.models import AccessLogEntry
from src.core.timezones import BOGOTA
from tests.integration.factories import (
    DOCUMENT,
    Graph,
    add_patient_records,
    commit,
    create_graph,
    sign_in,
)

LOG = "/review/audit-log"
FILE = "/review/audit-log/export"


@pytest.fixture
async def busy(session: AsyncSession, client: TestClient) -> tuple[TestClient, Graph]:
    """A clinic whose log has several kinds of entry, by two people."""
    graph = await create_graph(session)
    await add_patient_records(session, graph)
    elsewhere = await create_graph(session, name="Otra Clínica")
    await add_patient_records(session, elsewhere)
    await commit(session, graph)
    sign_in(client, elsewhere.admin).get("/review/patients")
    sign_in(client, graph.staff)
    client.get("/review/patients", params={"name": "gómez"})
    client.get(f"/review/patients/{graph.patient_id}")
    client.post(f"/review/patients/{graph.patient_id}/contact", json={})  # refused: no case
    client.get(LOG)  # refused: the log is the administrator's
    sign_in(client, graph.admin)
    client.post(f"/review/patients/{graph.patient_id}/contact", json={})
    return client, graph


def _rows(content: bytes) -> tuple[dict[str, Any], list[tuple[Any, ...]]]:
    book = openpyxl.load_workbook(io.BytesIO(content))
    heading, *rows = book["Registros"].iter_rows(values_only=True)
    assert heading == routes.HEADINGS
    return dict(book["Portada"].iter_rows(values_only=True)), rows


async def test_the_file_matches_the_screen_row_for_row(
    busy: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = busy
    today = str(
        (await session.scalar(select(AccessLogEntry.occurred_at).limit(1)))
        .astimezone(BOGOTA)
        .date()  # type: ignore[union-attr]
    )
    for filters in (
        {},
        {"action": "disclose"},
        {"user_id": str(graph.staff.id)},
        {"patient_id": str(graph.patient_id)},
        {"actor_kind": "staff", "resource": "patients"},
        {"date_from": today, "date_to": today},
        {"date_from": "2020-01-01", "date_to": "2020-01-31"},
    ):
        screen = client.get(LOG, params={**filters, "limit": 200}).json()
        answer = client.get(FILE, params=filters)
        assert answer.status_code == 200, answer.text
        cover, rows = _rows(answer.content)
        # The screen was read first, and that reading is an entry of its own.
        newest = max((entry["id"] for entry in screen["items"]), default=0)
        rows = [row for row in rows if row[-1] <= newest]
        assert [row[-1] for row in rows] == [entry["id"] for entry in screen["items"]], filters
        for row, entry in zip(rows, screen["items"], strict=True):
            when = dt.datetime.fromisoformat(entry["occurred_at"]).astimezone(BOGOTA)
            assert row[0] == f"{when:%Y-%m-%d %H:%M:%S}"
            who = entry["actor_name"] or routes.ACTOR_ES.get(entry["actor_id"])
            assert row[3] == (who or entry["actor_id"])
            assert row[1] == routes.ACTION_ES[AccessAction(entry["action"])]
            assert (row[5] or "").startswith(entry["patient_name"] or "")
            assert (row[6] == "Denegada") == (entry["outcome"] == "denied")
        if filters.get("date_to") == "2020-01-31":
            assert (rows, cover["Registros"]) == ([], 0)
        assert DOCUMENT.encode() not in answer.content

    _, everything = _rows(client.get(FILE).content)
    others = await session.scalars(
        select(AccessLogEntry.id).where(AccessLogEntry.clinic_id != graph.clinic_id)
    )
    assert (theirs := set(others))
    assert not theirs & {row[-1] for row in everything}


async def test_the_cover_says_what_it_is_and_where_the_chain_was(
    busy: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = busy
    await commit(session, graph)
    head = await session.scalar(select(AccessLogEntry).order_by(AccessLogEntry.id.desc()).limit(1))
    assert head is not None
    answer = client.get(FILE, params={"user_id": str(graph.staff.id), "date_from": "2026-01-01"})
    cover, rows = _rows(answer.content)
    assert (cover["Clínica"], cover["Generado por"]) == ("Clínica Prueba", "Laura Admin")
    assert (cover["Filtro: Cuenta"], cover["Filtro: Desde"]) == ("Mateo Recepción", "2026-01-01")
    assert cover["Registros"] == len(rows) > 0
    assert cover["Último registro de la cadena"] == head.id
    assert cover["Huella de ese registro"] == head.row_hash.hex()

    # Taking it is an entry too, which the file does not have.
    await commit(session, graph)
    own = await session.scalar(select(AccessLogEntry).order_by(AccessLogEntry.id.desc()).limit(1))
    assert own is not None
    assert (own.action, own.resource, own.actor_id) == (
        "export_generate",
        "audit_log",
        str(graph.admin.id),
    )
    assert own.detail == {"row_count": len(rows), "format": "xlsx"}
    assert own.id not in [row[-1] for row in rows]


async def test_what_was_seen_in_full_stands_out_and_the_words_are_spanish(
    busy: tuple[TestClient, Graph],
) -> None:
    client, _ = busy
    content = client.get(FILE).content
    sheet = openpyxl.load_workbook(io.BytesIO(content))["Registros"]
    by_action: dict[str, list[Any]] = {}
    for row in sheet.iter_rows(min_row=2):
        by_action.setdefault(str(row[1].value), []).append(row)
    shown, refused = by_action["Revelación"]
    assert (shown[7].value, refused[7].value) == ("Sí", "Intento denegado")
    for row in (shown, refused):
        assert {cell.fill.start_color.rgb for cell in row} == {"00FFF2CC"}
    assert shown[8].value == "datos: documento, teléfono, correo"
    assert sheet["H1"].fill.fill_type is None
    for row in by_action["Consulta"]:
        assert row[7].value is None
        assert row[0].fill.fill_type is None
    assert [
        row[6].value for row in by_action["Consulta"] if row[2].value.startswith("Sección")
    ] == ["Denegada"]
    [search] = [row for row in by_action["Consulta"] if "búsqueda" in (row[8].value or "")]
    assert search[8].value.startswith("búsqueda por: nombre; resultados: ")


async def test_the_csv_has_the_same_rows_under_the_same_cover(
    busy: tuple[TestClient, Graph],
) -> None:
    client, _ = busy
    excel = client.get(FILE)
    answer = client.get(FILE, params={"format": "csv"})
    assert answer.headers["content-type"].startswith("text/csv")
    lines = list(csv.reader(io.StringIO(answer.content.decode("utf-8-sig")), delimiter=";"))
    gap = lines.index([])
    assert lines[0][0] == "Bitácora de accesos"
    assert tuple(lines[gap + 1]) == routes.HEADINGS
    _, rows = _rows(excel.content)
    text = [["" if cell is None else str(cell) for cell in row] for row in rows]
    # One more: the entry the Excel file itself left.
    assert lines[gap + 3 :] == text


async def test_too_many_entries_is_a_refusal_and_not_a_part(
    busy: tuple[TestClient, Graph], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = busy
    monkeypatch.setattr(routes, "MOST_ROWS", 3)
    refused = client.get(FILE)
    assert refused.status_code == 422
    assert "más corto" in refused.json()["detail"]


async def test_the_file_in_english_has_no_spanish_labels(busy: tuple[TestClient, Graph]) -> None:
    """locale=en, which the dashboard sends in English mode, labels the file in English.

    Only the fixed chrome (headings, actions, resources, cover) turns English; the data
    cells are untouched. A Spanish action word in the file would mean a leak.
    """
    client, _ = busy
    content = client.get(FILE, params={"locale": "en"}).content
    book = openpyxl.load_workbook(io.BytesIO(content))
    assert book.sheetnames == ["Cover", "Records"]
    heading = next(book["Records"].iter_rows(values_only=True))
    assert heading[1] == "Action" and "Acción" not in heading
    cells = {cell for row in book["Records"].iter_rows(values_only=True) for cell in row}
    assert cells & {"Consulta", "Creación", "Cambio", "Revelación"} == set()
    assert cells & {"Read", "Creation", "Change", "Disclosure", "Sign-in"}
    cover = dict(book["Cover"].iter_rows(values_only=True))
    assert "Access log" in cover and "Bitácora de accesos" not in cover


def test_every_word_of_the_log_has_a_spanish_name() -> None:
    """Read out of the source, so a new resource without one fails here."""
    root = Path(next(iter(src.__path__)))
    code = "\n".join(file.read_text(encoding="utf-8") for file in root.rglob("*.py"))
    resources = set(re.findall(r'resource=f?"([a-z_]+)', code))
    resources |= set(re.findall(r'_record_staged\([^"]*"([a-z_]+)"', code))
    assert len(resources) > 15
    assert resources - set(routes.RESOURCE_ES) == set()
    views = re.findall(r'view=f?"([a-z-]+)', code)
    assert views and set(views) - set(routes.REPORT_ES) == set()
    programs = set(re.findall(r'actor_id="([a-z_]+)"', code))
    assert len(programs) >= 7
    assert programs - set(routes.ACTOR_ES) == set()
    assert set(routes.ACTION_ES) == set(AccessAction)
    assert set(routes.ACTOR_KIND_ES) == set(ActorKind)
    assert (
        set(re.findall(r'_on_account\(user, "([a-z_]+)"', code)) - set(routes.WORDS_ES) - {"role"}
        == set()
    )
