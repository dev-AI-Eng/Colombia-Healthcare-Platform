"""Review API against a real database.

`test_every_patient_data_route_records_an_audit_entry` reads the route list from
the OpenAPI document. A GET route added later under one of the
`PATIENT_DATA_ROUTES` prefixes without auditing fails there.
Patient-data routes under a new prefix must be added to that pattern.
"""

from __future__ import annotations

import datetime as dt
import re
import secrets
import uuid
from datetime import time

import psycopg
import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import Range
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts.models import User
from src.audit.models import AccessLogEntry
from src.core.config import Settings
from src.core.crypto import encrypt_bytes
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.documents.models import Document, DocumentKind, DocumentStatus
from src.exports.models import DataExport, ExportFormat, ExportReason, ExportStatus
from src.registry.models import Doctor, Patient
from src.scheduling.models import (
    AppointmentEvent,
    AppointmentEventKind,
    AppointmentStatus,
    AvailabilityException,
    AvailabilityRule,
    Escalation,
    EscalationReason,
    EscalationStatus,
    ExceptionKind,
)
from src.surgical.models import OperatingRoom, Surgery, SurgeryPriority, SurgeryStatus
from src.telemedicine.models import TelemedicineSession
from src.wellness.models import WellnessCheckin, WellnessStatus
from tests.integration.factories import (
    DOCUMENT,
    PHONE,
    Graph,
    add_patient_records,
    appointment,
    at,
    commit,
    create_graph,
    scope_client,
    sign_in,
)

PATIENT_DATA_ROUTES = re.compile(
    # `reports` is here because the follow-up list returns patient names, so it
    # is a disclosure however aggregated the screen looks. Rule 8 requires the
    # prefix added when a patient-data route arrives under a new one.
    # `/surgical/rooms` and `/surgical/anesthesiologists` carry no patient data,
    # so they are deliberately not matched -- only the waitlist and a surgery do.
    r"^(/review/(patients|appointments|consents|phone-bindings|escalations|reports|conflicts"
    r"|doctors/[^/]+/calendar|exports$|audit-log)"
    r"|/surgical/(waitlist|surgeries|approvals)"
    r"|/wellness/(checkins)"
    # Telemedicine session GETs name the patient; the token-gated public
    # `/telemedicine/join` link is not matched (it carries no session).
    r"|/telemedicine/sessions"
    # Every documents GET serves a clinical record: the list, one document's
    # metadata, its proposed matches, and the decrypted file download.
    r"|/documents)"
)


async def _prepare(session: AsyncSession, client: TestClient) -> tuple[Graph, uuid.UUID]:
    graph = await create_graph(session)
    appointment_id = await add_patient_records(session, graph)
    # One escalation, so `/review/escalations` has a row to return: the audit
    # check below refuses to pass on an empty response, since an endpoint that
    # returns nothing proves nothing about whether it audits.
    session.add(
        Escalation(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            reason=EscalationReason.NO_ACCEPTABLE_SLOT,
            status=EscalationStatus.OPEN,
            detail_es="No hay citas disponibles que el paciente pueda tomar.",
            context={},
        )
    )
    # `add_patient_records` has already committed, so this needs its own commit
    # to be visible to the TestClient, which uses a different session. The scope
    # is transaction-local, so it is rebound afterwards for the caller.
    await session.commit()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    scope_client(client, graph)
    return graph, appointment_id


async def _audit_count(session: AsyncSession) -> int:
    return int(await session.scalar(select(func.count()).select_from(AccessLogEntry)) or 0)


#: Routes that cannot answer without a parameter only the caller knows: the ROI
#: calculator needs the clinic's own prices. The call list looks 30 days ahead, and
#: the appointments of these tests are in a month further on.
REQUIRED_PARAMS: dict[str, dict[str, str]] = {
    "/review/reports/follow-up": {
        "end_date": (dt.datetime.now(tz=BOGOTA) + dt.timedelta(days=400)).date().isoformat()
    },
    "/review/reports/roi": {"consultation_price": "60000", "monthly_cost": "300000"},
    "/review/doctors/{doctor_id}/calendar": {"month": at(5, 9).strftime("%Y-%m")},
}


def _records_in(response: Response) -> int:
    """How many records a response carries. A download counts as one when it has content:
    the check that matters below is the audit entry, which a file needs as much as JSON."""
    if not response.headers["content-type"].startswith("application/json"):
        return 1 if response.content else 0
    return _records_returned(response.json())


def _records_returned(body: object) -> int:
    if isinstance(body, list):
        return len(body)
    if isinstance(body, dict):
        return int(body["total"]) if "total" in body else 1
    raise AssertionError(f"unexpected response body: {body!r}")


async def _something_everywhere(
    session: AsyncSession, graph: Graph, appointment_id: uuid.UUID
) -> None:
    """One event in the appointment's history, the doctor away that day, and one export."""
    own = {"clinic_id": graph.clinic_id}
    day = at(5, 9).date()
    session.add_all(
        [
            AppointmentEvent(
                **own,
                appointment_id=appointment_id,
                doctor_id=graph.doctor_id,
                location_id=graph.location_id,
                kind=AppointmentEventKind.BOOKED,
                actor="staff",
                channel="staff_web",
            ),
            AvailabilityException(
                **own, doctor_id=graph.doctor_id, on_date=day, kind=ExceptionKind.UNAVAILABLE
            ),
            DataExport(
                **own,
                requested_by=graph.admin.id,
                starts_on=day,
                ends_on=day,
                format=ExportFormat.CSV,
                reason_code=ExportReason.INTERNAL_AUDIT,
                justification="Revisión anual de la clínica.",
                ticket_reference="A-1",
                status=ExportStatus.REJECTED,
            ),
        ]
    )
    await commit(session, graph)


async def _finished_yesterday(session: AsyncSession, graph: Graph) -> None:
    """One completed appointment in the recent past, with both times recorded.

    The reporting routes bucket by date and default to the last 30 days, while
    `at()` anchors its fixtures to a *future* month -- deliberately, because
    the booking path refuses a start in the past. So a report of what already
    happened cannot see them, and `/reports/punctuality` answered with an empty
    list, which the audit check below rightly refuses to accept as proof that
    the route audits anything.

    Added here rather than in `_prepare` because it changes the clinic's
    appointment counts, and other tests in this file assert on those.
    """
    yesterday = dt.datetime.now(tz=BOGOTA) - dt.timedelta(days=1)
    finished = appointment(
        graph,
        yesterday.replace(hour=9, minute=0, second=0, microsecond=0),
        status=AppointmentStatus.COMPLETED,
    )
    finished.started_at = yesterday.replace(hour=9, minute=5, second=0, microsecond=0)
    finished.ended_at = yesterday.replace(hour=9, minute=25, second=0, microsecond=0)
    session.add(finished)
    await session.commit()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))


async def test_every_patient_data_route_records_an_audit_entry(
    session: AsyncSession, client: TestClient
) -> None:
    graph, appointment_id = await _prepare(session, client)
    await _finished_yesterday(session, graph)
    await _something_everywhere(session, graph, appointment_id)
    # A requested surgery so the surgical waitlist and detail routes return data.
    surgery = Surgery(
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        surgeon_id=graph.doctor_id,
        specialty="Ortopedia",
        priority=SurgeryPriority.ROUTINE,
        status=SurgeryStatus.REQUESTED,
    )
    session.add(surgery)
    # And one that took place, for the list of surgeries with a room and a time.
    session.add(
        Surgery(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            surgeon_id=graph.doctor_id,
            specialty="Ortopedia",
            priority=SurgeryPriority.ROUTINE,
            status=SurgeryStatus.COMPLETED,
            during=Range(at(4, 9), at(4, 10), bounds="[)"),
        )
    )
    # And one that waits for the approval of its surgeon, whose account is the one that asks.
    room = OperatingRoom(clinic_id=graph.clinic_id, name="Quirófano 1")
    anesthesiologist = Doctor(
        clinic_id=graph.clinic_id, full_name="Dra. Anestesia", specialty="Anestesiología"
    )
    session.add_all([room, anesthesiologist])
    await session.flush()
    session.add(
        Surgery(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            surgeon_id=graph.doctor_id,
            anesthesiologist_id=anesthesiologist.id,
            room_id=room.id,
            specialty="Ortopedia",
            priority=SurgeryPriority.ROUTINE,
            status=SurgeryStatus.SCHEDULED,
            during=Range(at(6, 9), at(6, 10), bounds="[)"),
        )
    )
    (await session.get_one(User, graph.admin.id)).doctor_id = graph.doctor_id
    # A wellness check-in so /wellness/checkins returns a row.
    session.add(
        WellnessCheckin(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            scheduled_for=at(5, 9),
            status=WellnessStatus.SCHEDULED,
        )
    )
    # A linked, OCR-read document so the list, detail, matches and download routes
    # all return data. The OCR text carries the patient's own document number, so
    # the matches route proposes them (DOCUMENT is this patient's cédula).
    document = Document(
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        kind=DocumentKind.TYPED,
        status=DocumentStatus.LINKED,
        mime_type="image/png",
        original_filename="historia.png",
        content_encrypted=encrypt_bytes(b"scanned-page"),
        ocr_text=f"Historia clinica. Documento: {DOCUMENT}",
    )
    session.add(document)
    # A telemedicine session so the list and detail routes name the patient. The
    # window is irrelevant to a GET (only the join link checks it).
    telemedicine = TelemedicineSession(
        clinic_id=graph.clinic_id,
        appointment_id=appointment_id,
        patient_id=graph.patient_id,
        provider="fake",
        provider_room="room",
        patient_url="https://video.example/room?role=patient",
        doctor_url="https://video.example/room?role=doctor",
        patient_token=secrets.token_urlsafe(24),
        doctor_token=secrets.token_urlsafe(24),
        valid_from=at(1, 0),
        valid_until=at(28, 23),
    )
    session.add(telemedicine)
    await session.commit()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    surgery_id = surgery.id
    document_id = document.id
    session_id = telemedicine.id
    paths = [
        path
        for path, operations in client.get("/openapi.json").json()["paths"].items()
        if "get" in operations and PATIENT_DATA_ROUTES.match(path)
    ]
    assert len(paths) >= 12, paths

    for template in paths:
        path = template.format(
            patient_id=graph.patient_id,
            appointment_id=appointment_id,
            doctor_id=graph.doctor_id,
            surgery_id=surgery_id,
            document_id=document_id,
            session_id=session_id,
        )
        before = await _audit_count(session)
        response = client.get(path, params=REQUIRED_PARAMS.get(template, {}))
        assert response.status_code == 200, (path, response.text)
        assert _records_in(response) > 0, (
            f"{path} returned no records, so this check would prove nothing"
        )
        assert await _audit_count(session) > before, f"{path} returned patient data unaudited"


async def test_patient_detail_masks_identifiers_and_includes_related_records(
    session: AsyncSession, client: TestClient
) -> None:
    graph, _ = await _prepare(session, client)
    body = client.get(f"/review/patients/{graph.patient_id}").json()

    assert body["given_names"] == "Ana"
    assert body["document_number_masked"] == "******" + DOCUMENT[-4:]
    assert body["phone_masked"] == "*********" + PHONE[-4:]
    assert body["email_masked"] == "a***@example.com"
    assert [c["active"] for c in body["consents"]] == [True]
    assert [b["relationship_kind"] for b in body["phone_bindings"]] == ["self"]
    assert body["appointments"][0]["start"] == at(5, 9).isoformat()


async def test_identifiers_are_stored_as_ciphertext(
    session: AsyncSession, settings: Settings
) -> None:
    graph = await create_graph(session)
    await session.commit()
    with psycopg.connect(settings.conninfo(admin=True)) as conn:
        row = conn.execute(
            "SELECT document_number, given_names, family_names, phone_e164, email"
            " FROM app.patients WHERE id = %s",
            (graph.patient_id,),
        ).fetchone()
    assert row is not None
    for stored, plaintext in zip(
        row, (DOCUMENT, "Ana", "Gómez Ruiz", PHONE, "ana.gomez@example.com"), strict=True
    ):
        assert isinstance(stored, bytes)
        assert stored[0] == 1  # key version
        assert plaintext.encode("utf-8") not in stored


async def test_blind_index_lookup(session: AsyncSession, client: TestClient) -> None:
    await _prepare(session, client)
    assert client.get("/review/patients", params={"phone": PHONE}).json()["total"] == 1
    assert client.get("/review/patients", params={"phone": "+573009999999"}).json()["total"] == 0
    assert client.get("/review/patients", params={"document_number": DOCUMENT}).json()["total"] == 1


async def test_soft_deleted_patient_disappears_from_every_patient_query(
    session: AsyncSession, client: TestClient
) -> None:
    graph, appointment_id = await _prepare(session, client)
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.deleted_at = at(1, 0)
    await session.commit()

    assert client.get(f"/review/patients/{graph.patient_id}").status_code == 404
    assert client.get("/review/patients", params={"phone": PHONE}).json()["total"] == 0
    assert client.get(f"/review/appointments/{appointment_id}").status_code == 404
    assert client.get("/review/appointments").json()["total"] == 0
    assert client.get("/review/consents").json()["total"] == 0
    # The remaining patient on the shared handset no longer shares it with anyone.
    assert client.get("/review/phone-bindings/shared").json() == []


async def test_shared_handset_lists_both_patients_without_the_number(
    session: AsyncSession, client: TestClient
) -> None:
    await _prepare(session, client)
    [handset] = client.get("/review/phone-bindings/shared").json()
    assert handset["patient_count"] == 2
    assert {m["relationship_kind"] for m in handset["members"]} == {"self", "guardian"}
    assert PHONE not in str(handset)


async def test_appointment_filters(session: AsyncSession, client: TestClient) -> None:
    graph, _ = await _prepare(session, client)
    session.add(appointment(graph, at(6, 9), status=AppointmentStatus.CANCELLED))
    await session.commit()

    def total(**params: str) -> int:
        return int(client.get("/review/appointments", params=params).json()["total"])

    assert total() == 2
    assert total(status="cancelled") == 1
    assert total(date_from=at(6, 0).date().isoformat()) == 1
    assert total(date_to=at(5, 0).date().isoformat()) == 1
    assert total(doctor_id=str(graph.doctor_id)) == 2
    assert client.get("/review/appointments", params={"status": "bogus"}).status_code == 422


async def test_doctor_detail_lists_availability(session: AsyncSession, client: TestClient) -> None:
    graph = await create_graph(session)
    scope_client(client, graph)
    session.add(
        AvailabilityRule(
            clinic_id=graph.clinic_id,
            doctor_id=graph.doctor_id,
            location_id=graph.location_id,
            weekday=2,
            start_time=time(8, 0),
            end_time=time(12, 0),
            valid_from=at(1, 0).date(),
        )
    )
    await session.commit()
    body = client.get(f"/review/doctors/{graph.doctor_id}").json()
    assert [(r["weekday_name"], r["start_time"]) for r in body["availability_rules"]] == [
        ("miércoles", "08:00:00")
    ]


@pytest.fixture
async def signed_in(session: AsyncSession, client: TestClient) -> TestClient:
    graph = await create_graph(session)
    await session.commit()
    return sign_in(client, graph.admin)


@pytest.mark.parametrize(
    "path", ["/review/patients/{id}", "/review/appointments/{id}", "/review/doctors/{id}"]
)
def test_unknown_ids_return_404(signed_in: TestClient, path: str) -> None:
    assert signed_in.get(path.format(id=uuid.uuid4())).status_code == 404


@pytest.mark.parametrize(
    "path", ["/review/patients", "/review/appointments", "/review/doctors", "/review/summary"]
)
async def test_naming_another_clinic_is_a_404_not_an_empty_list(
    session: AsyncSession, signed_in: TestClient, path: str
) -> None:
    """An empty list reads as "this clinic has no data". The answer is the same for a clinic
    that exists and one that does not, so an id does not say which exist."""
    other = await create_graph(session, name="Otra clínica")
    await session.commit()
    for clinic_id in (other.clinic_id, uuid.uuid4()):
        response = signed_in.get(path, params={"clinic_id": str(clinic_id)})
        assert response.status_code == 404, response.text


async def test_a_write_naming_another_clinic_is_a_404(
    session: AsyncSession, signed_in: TestClient
) -> None:
    """Found in the M3 delivery campaign: an upload for an unknown clinic reached the foreign
    key and answered 500, because only reads were covered by "the row-level policies simply
    match nothing"."""
    other = await create_graph(session, name="Otra clínica")
    await session.commit()
    for clinic_id in (other.clinic_id, uuid.uuid4()):
        upload = signed_in.post(
            "/onboarding/uploads",
            params={"clinic_id": str(clinic_id)},
            files={"file": ("a.csv", b"documento,nombre\n1,Ana\n", "text/csv")},
        )
        book = signed_in.post(
            "/review/appointments",
            params={"clinic_id": str(clinic_id)},
            json={
                "start": "2030-01-07T09:00:00-05:00",
                "patient_id": str(uuid.uuid4()),
                "doctor_id": str(uuid.uuid4()),
                "location_id": str(uuid.uuid4()),
                "appointment_type_id": str(uuid.uuid4()),
            },
        )
        assert upload.status_code == 404, upload.text
        assert book.status_code == 404, book.text


async def test_the_clinic_is_the_accounts_when_the_request_names_none(
    session: AsyncSession, signed_in: TestClient
) -> None:
    await create_graph(session, name="Otra clínica")
    await session.commit()
    assert [c["name"] for c in signed_in.get("/review/clinics").json()] == ["Clínica Prueba"]
    assert signed_in.get("/review/patients").json()["total"] == 1


def test_page_size_is_bounded(signed_in: TestClient) -> None:
    assert signed_in.get("/review/patients", params={"limit": 201}).status_code == 422
    assert signed_in.get("/review/patients", params={"offset": -1}).status_code == 422


async def test_summary_and_audit_chain(session: AsyncSession, client: TestClient) -> None:
    await _prepare(session, client)
    summary = client.get("/review/summary").json()
    assert summary["row_counts"]["patients"] == 2
    assert summary["open_cases"] == 1
    assert summary["appointments_by_status"] == {"scheduled": 1}
    # The test clinic has no public phone, so no first message or reminder could go out.
    assert summary["missing_setup"] == ["public_phone_e164"]

    client.get("/review/patients")
    log = client.get("/review/audit-log").json()
    assert log["total"] >= 2
    assert client.get("/review/audit-log/verify").json()["intact"] is True
