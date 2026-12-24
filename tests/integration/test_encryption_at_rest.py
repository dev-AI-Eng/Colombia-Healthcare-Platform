"""No identifier of a patient is stored as plain text, in any column of any table.

Real flows write the patient first: an import with a refused cell and a correction, an
appointment, a message, a case and its note. Then every row of every table is searched, so a
column added later is covered without being named here.
"""

from __future__ import annotations

import psycopg
from fastapi.testclient import TestClient
from psycopg import sql
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import Settings
from tests.integration.factories import at, create_graph, scope_client

#: Every value below belongs to one invented patient and appears nowhere else in the database.
DOCUMENT = "1077003311"
PHONE = "3147700331"
SECOND_PHONE = "3157700332"
#: Long, because ciphertext is stored as hexadecimal and five digits turn up in it by chance.
BAD_PHONE = "31477110022"
PLANTED = (
    DOCUMENT,
    PHONE,
    SECOND_PHONE,
    BAD_PHONE,
    "Xiomara",
    "Quintanilla",
    "xiomara.quintanilla@example.com",
    "Wilfredo",
)
FILE = (
    "tipo documento;documento;nombres;apellidos;celular;correo;acudiente;telefono acudiente\n"
    f"CC;{DOCUMENT};Xiomara;Quintanilla Zuluaga;{PHONE};{PLANTED[6]};Wilfredo;{SECOND_PHONE}\n"
    f"CC;1077003312;Xiomara;Quintanilla Mora;{BAD_PHONE};;;\n"
)


async def test_no_identifier_is_stored_as_plain_text(
    session: AsyncSession, client: TestClient, settings: Settings
) -> None:
    graph = await create_graph(session, hours=True)
    await session.commit()
    scope_client(client, graph)
    _import_and_use(client, graph)

    found = _search(settings, PLANTED)

    assert not found, "\n".join(found)


def _import_and_use(client: TestClient, graph) -> None:  # type: ignore[no-untyped-def]
    def ok(answer):  # type: ignore[no-untyped-def]
        assert answer.status_code < 400, (answer.request.url.path, answer.text)
        return answer.json() if answer.content else None

    upload = ok(client.post("/onboarding/uploads", files={"file": ("a.csv", FILE.encode())}))
    base = f"/onboarding/uploads/{upload['session_id']}"
    ok(client.post(f"{base}/validate"))
    sheet = upload["sheets"][0]["sheet"]
    fix = {"sheet": sheet, "row_number": 3, "cells": {"celular": f"{BAD_PHONE}1"}}
    ok(client.post(f"{base}/rows/correct", json=fix))
    committed = ok(client.post(f"{base}/commit"))
    assert sum(committed["created"].values()) == 1, committed

    [patient] = ok(client.get("/review/patients", params={"document_number": DOCUMENT}))["items"]
    agreed = {
        "purpose": "appointment_messaging",
        "channel": "whatsapp",
        "evidence_kind": "written",
        "evidence_ref": "Carpeta de Xiomara Quintanilla, folio 3",
        "policy_version": "2026-01",
    }
    ok(client.post(f"/review/patients/{patient['id']}/consents", json=agreed))
    ok(
        client.post(
            "/review/appointments",
            json={
                "start": at(6, 9).isoformat(),
                "patient_id": patient["id"],
                "doctor_id": str(graph.doctor_id),
                "location_id": str(graph.location_id),
                "appointment_type_id": str(graph.appointment_type_id),
            },
        )
    )
    said = {"sender_phone": f"+57{PHONE}", "text": "Quiero hablar con una persona, soy Xiomara"}
    turn = ok(client.post("/review/conversation/turn", json=said))
    assert turn["escalation_id"], turn
    [case] = ok(client.get("/review/escalations"))["items"]
    note = {"note": f"Se llamó a Xiomara Quintanilla al {PHONE}"}
    ok(client.post(f"/review/escalations/{case['id']}/resolve", json=note))


def _search(settings: Settings, values: tuple[str, ...]) -> list[str]:
    """Where any of the values can be read: as text, or as the plain bytes of a BYTEA."""
    needles = [f"%{v}%" for v in values]
    needles += [f"%{v.encode().hex()}%" for v in values]
    found = []
    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
    ) as owner:
        tables = owner.execute(
            "SELECT schemaname, tablename FROM pg_tables"
            " WHERE schemaname NOT IN ('pg_catalog', 'information_schema')"
        ).fetchall()
        assert len(tables) > 30, "the search is not seeing the schema"
        for schema, table in tables:
            rows = owner.execute(
                sql.SQL("SELECT t::text FROM {} AS t WHERE t::text ILIKE ANY(%s) LIMIT 3").format(
                    sql.Identifier(schema, table)
                ),
                (needles,),
            ).fetchall()
            found += [f"{schema}.{table}: {row[0][:300]}" for row in rows]
    return found
