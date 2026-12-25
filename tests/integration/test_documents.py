"""M8 document management, against a real PostgreSQL.

The two exit criteria this milestone can prove on its own are here, and must fail
if the guarantee is removed:

* **No document is linked to a patient without staff confirmation.**
  `propose_matches` returns candidates and leaves `patient_id` null; only
  `link_to_patient` sets it.
* **Every document access is audit-logged.** Ingest, OCR (a disclosure to the
  engine), proposing matches, linking and retrieving the bytes each leave an
  audit entry; the route-level half is in
  `test_review_api.py::test_every_patient_data_route_records_an_audit_entry`.

The accuracy exit criterion is not testable here: it needs the client's chosen
provider, an agreed threshold, and real records that rule 7 keeps out. Tests use
`FakeOcr`, never a live provider.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.crypto import decrypt_bytes
from src.documents import service
from src.documents.models import Document, DocumentKind, DocumentStatus
from src.documents.ocr import FakeOcr
from src.documents.repository import get_document
from tests.integration.factories import DOCUMENT, create_graph, scope_client

PAGE = b"\x89PNG scanned page bytes"


async def _count(session: AsyncSession, resource: str, action: str) -> int:
    total = await session.scalar(
        select(func.count())
        .select_from(text("audit.access_log"))
        .where(text(f"resource = '{resource}' AND action = '{action}'"))
    )
    return total or 0


async def _get(session: AsyncSession, graph, document_id: uuid.UUID) -> Document:
    view = await get_document(session, clinic_id=graph.clinic_id, document_id=document_id)
    assert view is not None
    return view.document


async def _typed(session: AsyncSession, graph, *, text_in: str = "") -> uuid.UUID:
    document = await service.ingest(
        session,
        clinic_id=graph.clinic_id,
        kind=DocumentKind.TYPED,
        mime_type="image/png",
        content=PAGE,
        filename="scan.png",
    )
    if text_in:
        await service.run_ocr(
            session,
            clinic_id=graph.clinic_id,
            document_id=document.id,
            engine=FakeOcr(text=text_in),
        )
    return document.id


def test_candidate_document_numbers_finds_cedulas_and_ignores_noise() -> None:
    text_in = "Historia. CC 1.020.304.050. Tel 3001112233 (11 dígitos). Edad 42."
    found = service.candidate_document_numbers(text_in)
    assert "1020304050" in found  # dotted cédula, dots stripped
    assert "42" not in found  # too short
    assert "30011122330" not in found  # 11 digits is out of the 6-10 range
    assert found == list(dict.fromkeys(found))  # de-duplicated


async def test_ingest_stores_the_file_encrypted(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    document = await service.ingest(
        session,
        clinic_id=graph.clinic_id,
        kind=DocumentKind.TYPED,
        mime_type="image/png",
        content=PAGE,
        filename="scan.png",
    )
    assert document.content_encrypted != PAGE  # not stored in the clear
    assert decrypt_bytes(document.content_encrypted) == PAGE
    assert document.patient_id is None  # nothing linked on upload
    assert await _count(session, "documents", "create") >= 1


async def test_ocr_reads_a_typed_page_and_audits_the_disclosure(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    document_id = await _typed(session, graph)
    engine = FakeOcr(text="Texto extraído")

    await service.run_ocr(
        session, clinic_id=graph.clinic_id, document_id=document_id, engine=engine
    )

    assert engine.seen == [(PAGE, "image/png")]  # the engine saw the decrypted bytes
    document = await _get(session, graph, document_id)
    assert document.ocr_text == "Texto extraído"
    assert document.status == DocumentStatus.EXTRACTED
    assert await _count(session, "documents", "disclose") >= 1


async def test_ocr_refuses_a_handwritten_page(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    document = await service.ingest(
        session,
        clinic_id=graph.clinic_id,
        kind=DocumentKind.HANDWRITTEN,
        mime_type="image/png",
        content=PAGE,
    )
    with pytest.raises(service.NotTyped):
        await service.run_ocr(
            session,
            clinic_id=graph.clinic_id,
            document_id=document.id,
            engine=FakeOcr(text="x"),
        )


async def test_ocr_without_an_engine_is_unavailable(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    document_id = await _typed(session, graph)
    with pytest.raises(service.OcrUnavailable):
        await service.run_ocr(
            session, clinic_id=graph.clinic_id, document_id=document_id, engine=None
        )


async def test_matches_propose_the_patient_but_link_nothing(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)  # patient's cédula is DOCUMENT
    document_id = await _typed(session, graph, text_in=f"Documento del paciente: {DOCUMENT}")

    matches = await service.propose_matches(
        session, clinic_id=graph.clinic_id, document_id=document_id
    )

    assert [m.patient_id for m in matches] == [graph.patient_id]
    # The exit criterion: proposing a match links nothing.
    document = await _get(session, graph, document_id)
    assert document.patient_id is None
    assert document.status == DocumentStatus.EXTRACTED


async def test_link_requires_an_existing_patient_and_sets_it(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    document_id = await _typed(session, graph)

    with pytest.raises(service.PatientNotFound):
        await service.link_to_patient(
            session, clinic_id=graph.clinic_id, document_id=document_id, patient_id=uuid.uuid4()
        )

    await service.link_to_patient(
        session,
        clinic_id=graph.clinic_id,
        document_id=document_id,
        patient_id=graph.patient_id,
    )
    document = await _get(session, graph, document_id)
    assert document.patient_id == graph.patient_id
    assert document.status == DocumentStatus.LINKED
    assert await _count(session, "documents", "update") >= 1


async def test_retrieve_decrypts_and_audits(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    document_id = await _typed(session, graph)
    before = await _count(session, "documents", "read")

    retrieved = await service.retrieve(session, clinic_id=graph.clinic_id, document_id=document_id)

    assert retrieved.content == PAGE  # decrypted back to the original
    assert retrieved.mime_type == "image/png"
    assert await _count(session, "documents", "read") > before  # retrieval is audited


async def test_an_unknown_document_is_not_found(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    with pytest.raises(service.NotFound):
        await service.retrieve(session, clinic_id=graph.clinic_id, document_id=uuid.uuid4())


async def test_upload_ocr_match_and_link_over_http(session: AsyncSession, client) -> None:
    graph = await create_graph(session)
    await session.commit()
    scope_client(client, graph)
    client.app.state.ocr_engine = FakeOcr(text=f"Paciente con documento {DOCUMENT}")

    created = client.post(
        "/documents",
        data={"kind": "typed"},
        files={"file": ("historia.png", PAGE, "image/png")},
    )
    assert created.status_code == 201, created.text
    document_id = created.json()["id"]
    assert created.json()["status"] == "uploaded"

    read = client.post(f"/documents/{document_id}/ocr")
    assert read.status_code == 200, read.text
    assert read.json()["status"] == "extracted"

    matches = client.get(f"/documents/{document_id}/matches")
    assert matches.status_code == 200
    assert [m["patient_id"] for m in matches.json()] == [str(graph.patient_id)]

    # Still unlinked until staff confirm.
    assert client.get(f"/documents/{document_id}").json()["patient_id"] is None

    linked = client.post(
        f"/documents/{document_id}/link", json={"patient_id": str(graph.patient_id)}
    )
    assert linked.status_code == 200, linked.text
    assert linked.json()["status"] == "linked"
    assert linked.json()["patient_id"] == str(graph.patient_id)

    download = client.get(f"/documents/{document_id}/content")
    assert download.status_code == 200
    assert download.content == PAGE


async def test_handwritten_index_fields_over_http(session: AsyncSession, client) -> None:
    graph = await create_graph(session)
    await session.commit()
    scope_client(client, graph)

    created = client.post(
        "/documents",
        data={"kind": "handwritten"},
        files={"file": ("nota.png", PAGE, "image/png")},
    )
    document_id = created.json()["id"]

    indexed = client.post(
        f"/documents/{document_id}/index",
        json={"document_date": "2024-03-15", "document_type": "Historia clínica"},
    )
    assert indexed.status_code == 200, indexed.text
    assert indexed.json()["document_date"] == "2024-03-15"
    assert indexed.json()["document_type"] == "Historia clínica"
