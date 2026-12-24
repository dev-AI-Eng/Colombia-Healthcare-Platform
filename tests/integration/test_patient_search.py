"""Finding a patient by the number staff actually type.

The patients screen has no search box, and the API's lookup was exact-match on a
blind index: it worked for "+573001112233" and returned nothing for
"300 111 2233". A blind index of the two spellings is two unrelated values, so
the failure is silent -- an empty list, which a receptionist reads as "this
patient is not in the system". That is the one answer a search box must never
give for somebody who is in the clinic, so these tests are the attempts a
receptionist would make, not the one spelling the index happens to hold.

A name is searched by part, in any order and without accents. It is encrypted, so the
clinic's names are opened in memory for each search and nothing of them is kept.
"""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.models import AccessLogEntry
from src.core.crypto import blind_index
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.registry.models import DocumentType, Patient
from src.scheduling.models import Escalation, EscalationReason, EscalationStatus
from tests.integration.factories import (
    DOCUMENT,
    PHONE,
    Graph,
    appointment,
    at,
    create_graph,
    scope_client,
)

PASSPORT = "AB1234567"


@pytest.fixture
async def scoped(session: AsyncSession, client: TestClient):  # type: ignore[no-untyped-def]
    graph = await create_graph(session)
    await session.commit()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    yield scope_client(client, graph), graph


def _ids(response) -> set[str]:  # type: ignore[no-untyped-def]
    assert response.status_code == 200, response.text
    return {item["id"] for item in response.json()["items"]}


# ------------------------------------------------------------------ the phone


@pytest.mark.parametrize(
    "typed",
    [
        PHONE,  # +573001112233, the one spelling the index holds
        "3001112233",  # how people say it
        "300 111 2233",
        "(300) 111-2233",
        "+57 300 111 2233",
        "57 300 111 2233",
    ],
)
def test_the_phone_is_found_however_staff_type_it(scoped, typed: str) -> None:  # type: ignore[no-untyped-def]
    client, graph = scoped
    found = _ids(client.get("/review/patients", params={"phone": typed}))
    assert str(graph.patient_id) in found, f"{typed!r} found nobody"


def test_a_number_no_patient_has_is_an_empty_list_not_an_error(scoped) -> None:  # type: ignore[no-untyped-def]
    client, _ = scoped
    response = client.get("/review/patients", params={"phone": "+573159998877"})
    assert response.status_code == 200
    assert response.json()["items"] == []


@pytest.mark.parametrize("rubbish", ["abc", "12", "'; DROP TABLE patients; --"])
def test_something_that_is_not_a_phone_number_is_a_request_error(scoped, rubbish: str) -> None:  # type: ignore[no-untyped-def]
    """A 422, not an empty list: "no such patient" and "that is not a phone
    number" need different responses from the person typing."""
    client, _ = scoped
    response = client.get("/review/patients", params={"phone": rubbish})
    assert response.status_code == 422, response.text


def test_an_empty_search_box_lists_everyone(scoped) -> None:  # type: ignore[no-untyped-def]
    """A cleared box must go back to the full list, not to a 422."""
    client, graph = scoped
    found = _ids(client.get("/review/patients", params={"phone": "", "document_number": "  "}))
    assert str(graph.patient_id) in found


# ----------------------------------------------------------- the document number


@pytest.mark.parametrize(
    "typed",
    [
        DOCUMENT,  # 1020304050
        "1.020.304.050",  # the way Colombians write a cédula
        " 1020304050 ",  # Excel and copy-paste leave spaces
        "1020304050.0",  # a float that happens to be whole
    ],
)
def test_the_document_is_found_however_staff_type_it(scoped, typed: str) -> None:  # type: ignore[no-untyped-def]
    client, graph = scoped
    found = _ids(client.get("/review/patients", params={"document_number": typed}))
    assert str(graph.patient_id) in found, f"{typed!r} found nobody"


async def test_a_passport_is_found_in_whatever_case_it_is_typed(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    """Passports carry letters. The importer stores them upper-case, so a
    receptionist typing the lower-case form must still reach the record."""
    client, graph = scoped
    traveller = Patient(
        clinic_id=graph.clinic_id,
        document_type=DocumentType.PA,
        document_number=PASSPORT,
        document_number_bidx=blind_index(PASSPORT),
        given_names="Lucas",
        family_names="Martin",
    )
    session.add(traveller)
    await session.commit()

    found = _ids(client.get("/review/patients", params={"document_number": "ab1234567"}))
    assert str(traveller.id) in found


@pytest.mark.parametrize(
    "typed",
    [
        "1020 304 050",  # spaces
        "1-020-304-050",  # hyphens
        "AB 1234567",  # a passport with a space
        "AB-1234567",  # a passport with a hyphen
        "1020\u2013304050",  # an en dash, which Word and Excel paste in
        "1020\u00a0304050",  # a no-break space, the same
    ],
)
def test_a_number_with_spaces_or_dashes_is_refused_with_a_message(
    scoped,  # type: ignore[no-untyped-def]
    typed: str,
) -> None:
    """The client's decision on item 7 of the M3 report: keep refusing spaces and
    dashes, but say so. Before, these answered an empty list, which a receptionist
    reads as "this patient is not in the system"."""
    client, _ = scoped
    response = client.get("/review/patients", params={"document_number": typed})
    assert response.status_code == 422, f"{typed!r}: {response.text}"
    assert "sin espacios ni guiones" in response.json()["detail"]


def test_a_partial_number_matches_nobody_rather_than_everybody(scoped) -> None:  # type: ignore[no-untyped-def]
    """The match is exact by design -- the index cannot do prefixes. The screen
    says so; the API's part is to return nobody, not a guess."""
    client, _ = scoped
    assert client.get("/review/patients", params={"document_number": "10203"}).json()["items"] == []


# --------------------------------------------------------------- what stays hidden


async def test_a_search_never_reaches_another_clinics_patient(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    """The same cédula in two clinics is two people. Searching one clinic for it
    must not surface the other's -- the clinic scope is the barrier, and the new
    canonicalisation must not have loosened it."""
    client, graph = scoped
    neighbour: Graph = await create_graph(session, name="Clínica Vecina")
    await session.commit()

    found = _ids(client.get("/review/patients", params={"document_number": DOCUMENT}))
    assert str(neighbour.patient_id) not in found
    assert str(graph.patient_id) in found


async def test_a_soft_deleted_patient_is_not_found(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    client, graph = scoped
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.deleted_at = dt.datetime.now(tz=dt.UTC)
    await session.commit()

    found = _ids(client.get("/review/patients", params={"phone": PHONE}))
    assert str(graph.patient_id) not in found


# ----------------------------------------------- EPS and the secondary contact


async def test_the_eps_and_secondary_contact_the_import_holds_are_shown(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    """The importer has carried `eps` and the secondary contact since migration
    0005, and `PatientOut` never returned them, so the screen could not show
    what the import held. The client asked for both fields as if they were
    missing; the data was there and the response dropped it."""
    client, graph = scoped
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.eps = "Sanitas"
    patient.secondary_contact_name = "Camila Gómez"
    patient.secondary_contact_phone = "+573105550199"
    await session.commit()

    row = client.get("/review/patients", params={"document_number": DOCUMENT}).json()["items"][0]
    assert row["eps"] == "Sanitas"
    assert row["secondary_contact_name"] == "Camila Gómez"


async def test_the_secondary_phone_is_masked_like_every_other_identifier(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    """A second phone is a second route to the patient and is no less an
    identifier for being a relative's. A staff session sees it masked, exactly
    as it sees the patient's own."""
    client, graph = scoped
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.secondary_contact_phone = "+573105550199"
    await session.commit()

    row = client.get("/review/patients", params={"document_number": DOCUMENT}).json()["items"][0]
    masked = row["secondary_contact_phone_masked"]
    assert masked is not None
    assert masked != "+573105550199"
    assert masked.endswith("0199")
    assert row["identifiers_masked"] is True


def test_a_patient_with_no_eps_or_secondary_contact_returns_nulls(scoped) -> None:  # type: ignore[no-untyped-def]
    client, _ = scoped
    row = client.get("/review/patients", params={"document_number": DOCUMENT}).json()["items"][0]
    assert row["eps"] is None
    assert row["secondary_contact_name"] is None
    assert row["secondary_contact_phone_masked"] is None


# ------------------------------------------------------------------- by the name


async def _patient(session: AsyncSession, graph: Graph, given: str, family: str, doc: str) -> str:
    patient = Patient(
        clinic_id=graph.clinic_id,
        document_type=DocumentType.CC,
        document_number=doc,
        document_number_bidx=blind_index(doc),
        given_names=given,
        family_names=family,
    )
    session.add(patient)
    await session.flush()
    return str(patient.id)


async def test_a_patient_is_found_by_part_of_the_name_in_any_order_without_accents(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    client, graph = scoped
    nunez = await _patient(session, graph, "Fernanda", "Núñez Gómez", "1099000001")
    other = await _patient(session, graph, "Fernando", "Ocampo Díaz", "1099000002")
    await session.commit()

    for typed in ("nunez", "GÓMEZ fernanda", "  fer nuñ ", "Núñez"):
        found = _ids(client.get("/review/patients", params={"name": typed}))
        assert nunez in found, f"{typed!r} found nobody"
        assert other not in found, typed
    assert {nunez, other} <= _ids(client.get("/review/patients", params={"name": "fernand"}))
    assert _ids(client.get("/review/patients", params={"name": "zzyzx"})) == set()


async def test_a_name_search_stays_in_the_clinic_and_skips_deleted_patients(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    client, graph = scoped
    deleted = await _patient(session, graph, "Zoraida", "Borrada", "1099000003")
    row = await session.get(Patient, deleted)
    assert row is not None
    row.deleted_at = dt.datetime.now(tz=dt.UTC)
    await session.commit()
    neighbour = await create_graph(session, name="Clínica Vecina")
    await _patient(session, neighbour, "Zoraida", "Vecina", "1099000004")
    await session.commit()

    assert _ids(client.get("/review/patients", params={"name": "zoraida"})) == set()


@pytest.mark.parametrize("typed", ["a", "--", "x" * 81])
def test_a_name_too_short_or_too_long_is_refused_with_a_message(scoped, typed: str) -> None:  # type: ignore[no-untyped-def]
    client, _ = scoped
    response = client.get("/review/patients", params={"name": typed})
    assert response.status_code == 422, response.text
    assert "al menos dos letras" in response.json()["detail"]


async def test_a_search_that_finds_nobody_is_recorded_without_what_was_typed(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    client, _ = scoped
    client.get("/review/patients", params={"name": "zzyzx"})
    entry = await session.scalar(select(AccessLogEntry).order_by(AccessLogEntry.id.desc()).limit(1))
    assert entry is not None
    assert (entry.resource, entry.resource_id) == ("patients", "search")
    assert "zzyzx" not in str(vars(entry))


# ------------------------------------------- one patient's rows in the other lists


async def test_the_lists_narrow_to_one_patient(
    scoped,  # type: ignore[no-untyped-def]
    session: AsyncSession,
) -> None:
    """What the search of Citas, Pendientes and Seguimiento asks for once a patient is chosen."""
    client, graph = scoped
    other = await _patient(session, graph, "Otra", "Persona", "1099000005")
    ids = {str(graph.patient_id), other}
    for hour, patient_id in enumerate(ids, start=9):
        session.add(appointment(graph, at(5, hour), patient_id=uuid.UUID(patient_id)))
        session.add(
            Escalation(
                clinic_id=graph.clinic_id,
                patient_id=uuid.UUID(patient_id),
                reason=EscalationReason.NO_ACCEPTABLE_SLOT,
                status=EscalationStatus.OPEN,
                detail_es="Prueba.",
                context={},
            )
        )
    await session.commit()

    end = (dt.date.today() + dt.timedelta(days=400)).isoformat()
    for path, extra in (
        ("/review/appointments", {}),
        ("/review/escalations", {}),
        ("/review/reports/follow-up", {"end_date": end}),
    ):

        def shown(params: dict[str, str], path: str = path) -> set[str]:
            answer = client.get(path, params=params)
            assert answer.status_code == 200, answer.text
            body = answer.json()
            rows = body if isinstance(body, list) else body["items"]
            return {row["patient_id"] for row in rows}

        assert shown(extra) == ids, path
        assert shown({**extra, "patient_id": other}) == {other}, path
