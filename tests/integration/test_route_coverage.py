"""Every route of the API: who may call it, whose data it touches, and the audit entry it leaves.

The routes come from the application, so one that is missing from `ROUTES` fails here, and one that
touches a patient's data has to be called, for real, and leave the entry it declares.

    python -m tests.integration.test_route_coverage     # the same table, as a report
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import pytest
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.app import create_app
from src.audit.models import AccessLogEntry
from src.core.crypto import blind_index
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.identity.models import (
    BindingRelationship,
    Consent,
    ConsentChannel,
    ConsentPurpose,
    EvidenceKind,
    PhoneBinding,
)
from src.registry.models import DocumentType, Patient
from src.scheduling.models import AppointmentStatus, Escalation, EscalationReason, EscalationStatus
from tests.integration.factories import (
    RESOLVED,
    Graph,
    add_patient_records,
    appointment,
    at,
    create_graph,
    sign_in,
)

OWN_PHONE = "+573009998877"


class Who(StrEnum):
    PUBLIC = "anyone"
    STAFF = "staff"
    ADMIN = "administrator"


@dataclass(slots=True)
class World:
    """One clinic with one of everything a route can be asked about."""

    graph: Graph
    client: TestClient
    #: Path parameters, by the name the routes give them.
    ids: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Route:
    who: Who
    #: Whose data, in the words of the coverage report. Empty when it touches nobody's.
    data: str = ""
    #: "action resource" of every entry a call must leave. Required when `data` is set.
    audit: tuple[str, ...] = ()
    body: Callable[[World], dict[str, Any]] | None = None
    params: dict[str, str] = field(default_factory=dict)
    #: The body is a page's form, not JSON.
    form: bool = False
    #: Whatever the request needs that the world does not have yet.
    prepare: Callable[[World], None] | None = None
    #: The test that proves the entry, for a request this file cannot make.
    tested_in: str = ""
    #: What it serves, when that is nobody's data.
    note: str = ""


CSV = (
    b"tipo documento;documento;nombres;apellidos;celular\n"
    b"CC;1055660001;Ana;Perez Gomez;3101234567\n"
)


def _upload(world: World, content: bytes = CSV) -> None:
    answer = world.client.post("/onboarding/uploads", files={"file": ("a.csv", content)})
    assert answer.status_code == 201, answer.text
    world.ids["session_id"] = answer.json()["session_id"]
    world.ids["sheet"] = answer.json()["sheets"][0]["sheet"]


def _validated(world: World, content: bytes = CSV) -> None:
    _upload(world, content)
    answer = world.client.post(f"/onboarding/uploads/{world.ids['session_id']}/validate")
    assert answer.status_code == 200, answer.text


def _validated_with_a_doubt(world: World) -> None:
    """A phone nobody can be called on: the row waits for a person, so the screen shows it."""
    _validated(world, CSV + b"CC;1055660002;Luis;Gomez Diaz;12\n")
    world.ids["row_number"] = "3"


def _booking(world: World) -> dict[str, Any]:
    return {
        "start": at(6, 9).isoformat(),
        "patient_id": str(world.graph.patient_id),
        "doctor_id": str(world.graph.doctor_id),
        "location_id": str(world.graph.location_id),
        "appointment_type_id": str(world.graph.appointment_type_id),
    }


_ACCOUNTS = "tests/integration/test_accounts.py"
_EXPORTS = "tests/integration/test_data_exports.py"
_SURGICAL = "tests/integration/test_surgical.py"
_WELLNESS = "tests/integration/test_wellness.py"
_DOCUMENTS = "tests/integration/test_documents.py"
_TELEMEDICINE = "tests/integration/test_telemedicine.py"
# The GET reads of M6/M7/M8 are exercised, and their audit entries asserted, by
# the patient-data route sweep in test_review_api (it signs in as the administrator).
_DATA_SWEEP = (
    "tests/integration/test_review_api.py::test_every_patient_data_route_records_an_audit_entry"
)
_UPLOADED = f"{Path(__file__).name}::test_a_file_leaves_an_entry_when_it_arrives"
_PATIENT = "a patient's appointment"
_MASKED = "patients, identifiers masked"
_STAGED = "rows of an import, as the clinic's file has them"
_NAMES = "patient names in a report"

ROUTES: dict[str, Route] = {
    # ------------------------------------------------------------- nobody's data
    "GET /healthz": Route(Who.PUBLIC, note="the process is up"),
    "GET /readyz": Route(Who.PUBLIC, note="the database answers"),
    "GET /webhooks/whatsapp": Route(Who.PUBLIC, note="Meta's subscription check"),
    "GET /review/summary": Route(Who.STAFF, note="counts"),
    "GET /review/clinics": Route(Who.STAFF, note="the clinic's own name"),
    "GET /review/locations": Route(Who.STAFF, note="the clinic's sites"),
    "GET /review/appointment-types": Route(Who.STAFF, note="the clinic's services"),
    "GET /review/doctors": Route(Who.STAFF, note="the clinic's doctors"),
    "GET /review/doctors/{doctor_id}": Route(Who.STAFF, note="a doctor's hours"),
    "GET /review/availability/slots": Route(Who.STAFF, note="free times"),
    "GET /review/live": Route(Who.STAFF, note="that something changed, never what"),
    "GET /review/protocols": Route(Who.ADMIN, note="the clinic's own protocol wording"),
    "PUT /review/protocols/{topic}": Route(
        Who.ADMIN,
        "the clinic's own configuration",
        ("update clinic_protocols",),
        body=lambda _: {
            "title": "Nota de confirmación",
            "content": "Recuerde traer su documento de identidad.",
            "active": True,
        },
    ),
    "GET /review/settings": Route(Who.ADMIN, note="the clinic's own phone, addresses and switches"),
    "PUT /review/settings": Route(
        Who.ADMIN,
        "the clinic's own configuration",
        ("update clinic_settings",),
        body=lambda _: {
            "phone": "601 555 0101",
            "locations": [],
            "arrive_minutes_early": 20,
            "sms_enabled": False,
            "export_second_approver": False,
        },
    ),
    "GET /review/appointments/{appointment_id}/message": Route(
        Who.STAFF,
        "the message a Send button would send, and why it may not",
        ("read patients", "read appointments"),
    ),
    "POST /review/appointments/{appointment_id}/message": Route(
        Who.STAFF,
        "the patient's phone, to send their appointment's message",
        (
            "read patients",
            "read appointments",
            "update appointments",
            "create appointment_messages",
        ),
        tested_in="tests/integration/test_staff_messages.py"
        "::test_staff_see_the_message_then_send_it_once_and_it_is_audited",
    ),
    "POST /review/doctors/{doctor_id}/exceptions": Route(
        Who.ADMIN,
        "a day off on a doctor's schedule",
        ("create availability_exceptions",),
        body=lambda _: {"on_date": "2026-12-24", "kind": "unavailable"},
    ),
    "GET /review/onboarding-status": Route(Who.ADMIN, note="counts, and the names of files"),
    "GET /onboarding/profiles": Route(Who.ADMIN, note="column names of earlier files"),
    "GET /onboarding/canonical-fields": Route(Who.ADMIN, note="the fields an import can fill"),
    "GET /onboarding/test-console": Route(Who.ADMIN, note="a developer's page"),
    "GET /onboarding/test-console/fixture/{name}": Route(Who.ADMIN, note="an invented spreadsheet"),
    "GET /onboarding/demo": Route(Who.ADMIN, note="a developer's page"),
    "GET /onboarding/start": Route(Who.ADMIN, note="a redirect"),
    "GET /onboarding/": Route(Who.ADMIN, note="the upload form and the names of earlier files"),
    # ----------------------------------------------------- accounts and sessions
    # Each of these is an entry about the person signing in, made under their own name.
    "POST /auth/sign-in": Route(
        Who.PUBLIC,
        "a member of staff's account",
        ("sign_in users",),
        tested_in=f"{_ACCOUNTS}::test_five_failures_lock_the_account_whichever_factor_fails",
    ),
    "POST /auth/second-factor": Route(
        Who.PUBLIC,
        "a member of staff's account",
        ("sign_in users",),
        tested_in=f"{_ACCOUNTS}::test_a_password_and_a_code_open_a_session",
    ),
    "POST /auth/activation": Route(
        Who.PUBLIC, note="the invited person's own name, to whoever holds the link"
    ),
    "POST /auth/activation/complete": Route(
        Who.PUBLIC,
        "a member of staff's account",
        ("update users",),
        tested_in=f"{_ACCOUNTS}::test_an_invited_person_chooses_their_own_password_and_signs_in",
    ),
    "GET /auth/session": Route(Who.STAFF, note="the signed-in person's own account"),
    "DELETE /auth/session": Route(Who.STAFF, "a member of staff's account", ("sign_out users",)),
    "POST /auth/password": Route(
        Who.STAFF,
        "a member of staff's account",
        ("update users",),
        tested_in=f"{_ACCOUNTS}::test_changing_the_password_ends_the_other_sessions",
    ),
    "GET /review/users": Route(Who.ADMIN, note="the clinic's own accounts"),
    "POST /review/users": Route(
        Who.ADMIN,
        "a member of staff's account",
        ("create users",),
        body=lambda _: {"full_name": "Eva Ríos", "email": "eva@clinica.example", "role": "staff"},
    ),
    "POST /review/users/{user_id}/reset": Route(
        Who.ADMIN, "a member of staff's account", ("update users",)
    ),
    "POST /review/users/{user_id}/disable": Route(
        Who.ADMIN, "a member of staff's account", ("update users",)
    ),
    "POST /review/users/{user_id}/enable": Route(
        Who.ADMIN, "a member of staff's account", ("update users",)
    ),
    "POST /review/users/{user_id}/role": Route(
        Who.ADMIN,
        "a member of staff's account",
        ("update users",),
        body=lambda _: {"role": "clinic_admin"},
    ),
    "POST /review/users/{user_id}/doctor": Route(
        Who.ADMIN,
        "a member of staff's account",
        ("update users",),
        body=lambda world: {"doctor_id": str(world.graph.doctor_id)},
    ),
    # ------------------------------------------------------------------ patients
    "GET /review/patients": Route(Who.STAFF, _MASKED, ("read patients",)),
    "GET /review/patients/{patient_id}": Route(
        Who.STAFF,
        "a patient, identifiers masked, with their authorizations and appointments",
        ("read patients", "read consents", "read phone_bindings", "read appointments"),
    ),
    "PATCH /review/patients/{patient_id}": Route(
        Who.STAFF,
        "a patient's contact data",
        ("update patients", "create phone_bindings"),
        body=lambda _: {"phone": "3154445566"},
    ),
    "DELETE /review/patients/{patient_id}": Route(
        Who.ADMIN,
        "a deleted patient, why, and whether their scans were erased",
        ("delete patients", "update consents", "update phone_bindings", "delete documents"),
        tested_in="tests/integration/test_patient_deletion.py::test_a_deleted_patient_is_gone",
    ),
    "POST /review/patients/{patient_id}/contact": Route(
        Who.STAFF,
        "a patient's contact data, in full",
        ("disclose patients",),
        body=lambda world: {"escalation_id": world.ids["escalation_id"]},
    ),
    "POST /review/patients/{patient_id}/consents": Route(
        Who.STAFF,
        "a patient's authorization",
        ("create consents",),
        body=lambda _: {
            "purpose": "appointment_messaging",
            "channel": "whatsapp",
            "evidence_kind": "written",
            "policy_version": "v1",
        },
    ),
    "POST /review/patients/{patient_id}/consents/withdraw": Route(
        Who.STAFF,
        "a patient's authorization",
        ("update consents",),
        body=lambda _: {"purpose": "appointment_messaging"},
    ),
    "GET /review/consents": Route(Who.STAFF, "patients' authorizations", ("read consents",)),
    "GET /review/phone-bindings/shared": Route(
        Who.STAFF, "patients who share a phone", ("read phone_bindings",)
    ),
    # -------------------------------------------------------------- appointments
    "GET /review/appointments": Route(Who.STAFF, _PATIENT, ("read appointments",)),
    "GET /review/appointments/{appointment_id}": Route(Who.STAFF, _PATIENT, ("read appointments",)),
    "GET /review/appointments/{appointment_id}/history": Route(
        Who.STAFF, "what happened to a patient's appointment", ("read appointments",)
    ),
    "GET /review/doctors/{doctor_id}/calendar": Route(
        Who.STAFF,
        _PATIENT,
        ("read appointments",),
        params={"month": at(1, 0).strftime("%Y-%m")},
    ),
    "GET /review/conflicts": Route(Who.STAFF, _PATIENT, ("read appointments",)),
    "POST /review/appointments": Route(
        Who.STAFF, _PATIENT, ("create appointments",), body=_booking
    ),
    "POST /review/appointments/holds": Route(
        Who.STAFF, _PATIENT, ("create appointments",), body=_booking
    ),
    "POST /review/appointments/{appointment_id}/confirm": Route(
        Who.STAFF,
        _PATIENT,
        ("update appointments",),
        prepare=lambda world: world.ids.update(appointment_id=world.ids["hold_id"]),
    ),
    "POST /review/appointments/{appointment_id}/cancel": Route(
        Who.STAFF, _PATIENT, ("update appointments",), body=lambda _: {"reason": "llamó"}
    ),
    "POST /review/appointments/{appointment_id}/reschedule": Route(
        Who.STAFF,
        _PATIENT,
        ("create appointments",),
        body=lambda _: {"start": at(6, 9).isoformat()},
    ),
    "POST /review/appointments/{appointment_id}/attendance/{step}": Route(
        Who.STAFF,
        _PATIENT,
        ("update appointments",),
        prepare=lambda world: world.ids.update(
            step="check_in", appointment_id=world.ids["late_id"]
        ),
    ),
    # --------------------------------------------------------------------- cases
    "GET /review/escalations": Route(Who.STAFF, "pending cases", ("read escalations",)),
    "POST /review/escalations/{escalation_id}/resolve": Route(
        Who.STAFF, "pending cases", ("update escalations",), body=lambda _: RESOLVED
    ),
    # ------------------------------------------------------------------- reports
    "GET /review/reports/follow-up": Route(
        Who.STAFF, _NAMES, ("read appointments",), params={"end_date": "2030-12-31"}
    ),
    "GET /review/reports/summary": Route(Who.ADMIN, "totals", ("read reports/summary",)),
    "GET /review/reports/zones": Route(Who.ADMIN, "totals", ("read reports/zones",)),
    "GET /review/reports/punctuality": Route(Who.ADMIN, "totals", ("read reports/punctuality",)),
    "GET /review/reports/doctors": Route(Who.ADMIN, "totals", ("read reports/doctors",)),
    "GET /review/reports/roi": Route(
        Who.ADMIN,
        "totals",
        ("read reports/roi",),
        params={"consultation_price": "60000", "monthly_cost": "300000"},
    ),
    "GET /review/reports/appointments": Route(Who.ADMIN, _MASKED, ("read appointments",)),
    "GET /review/reports/summary/export": Route(
        Who.ADMIN, "totals", ("read reports/summary.xlsx",), params={"format": "xlsx"}
    ),
    "GET /review/reports/appointments/export": Route(
        Who.ADMIN, _MASKED, ("read appointments",), params={"format": "xlsx"}
    ),
    # ----------------------------------------------------------------- audit log
    "GET /review/audit-log": Route(
        Who.ADMIN, "who did what to whom, identifiers masked", ("read audit_log",)
    ),
    "GET /review/audit-log/export": Route(
        Who.ADMIN, "who did what to whom, identifiers masked", ("export_generate audit_log",)
    ),
    "GET /review/audit-log/verify": Route(Who.ADMIN, "entry numbers", ("read audit_log",)),
    # --------------------------------------------------- patients' data in full
    "GET /review/exports": Route(Who.ADMIN, "why each file was asked for", ("read data_exports",)),
    "POST /review/exports": Route(
        Who.ADMIN,
        "patients, identifiers in full",
        ("export_request data_exports", "export_generate data_exports", "disclose patients"),
        tested_in=f"{_EXPORTS}::test_every_step_and_every_patient_is_in_the_log",
    ),
    "POST /review/exports/{export_id}/approve": Route(
        Who.ADMIN,
        "patients, identifiers in full",
        ("export_approve data_exports",),
        tested_in=f"{_EXPORTS}::test_a_second_administrator_approves_with_their_own_proof",
    ),
    "POST /review/exports/{export_id}/reject": Route(
        Who.ADMIN,
        "why a file was asked for",
        ("export_reject data_exports",),
        tested_in=f"{_EXPORTS}::test_a_rejected_request_never_becomes_a_file",
    ),
    "POST /review/exports/{export_id}/link": Route(
        Who.ADMIN,
        "a link to patients' identifiers in full",
        ("read data_exports",),
        tested_in=f"{_EXPORTS}::test_every_step_and_every_patient_is_in_the_log",
    ),
    "GET /review/exports/{export_id}/download": Route(
        Who.ADMIN,
        "patients, identifiers in full",
        ("export_download data_exports",),
        tested_in=f"{_EXPORTS}::test_every_step_and_every_patient_is_in_the_log",
    ),
    # ------------------------------------------------------------- conversations
    "POST /review/conversation/turn": Route(
        Who.STAFF,
        "a patient's message",
        ("update appointments",),
        body=lambda _: {"sender_phone": OWN_PHONE, "text": "sí"},
    ),
    "POST /review/conversation/reminder": Route(
        Who.STAFF,
        _PATIENT,
        ("read appointments",),
        body=lambda _: {"sender_phone": OWN_PHONE},
    ),
    "POST /webhooks/whatsapp": Route(
        Who.PUBLIC,
        "a patient's message",
        ("update appointments",),
        tested_in="tests/integration/test_whatsapp_webhook.py::"
        "test_a_confirmation_by_whatsapp_confirms_replies_and_records_the_channel",
    ),
    # ------------------------------------------------------------------- imports
    "POST /onboarding/uploads": Route(
        Who.ADMIN, "a clinic's file of patients", ("create import_sessions",), tested_in=_UPLOADED
    ),
    "POST /onboarding/upload": Route(
        Who.ADMIN, "a clinic's file of patients", ("create import_sessions",), tested_in=_UPLOADED
    ),
    "GET /onboarding/uploads/{session_id}": Route(
        Who.ADMIN, note="column names and counts, never a cell"
    ),
    "POST /onboarding/uploads/{session_id}/structure": Route(
        Who.ADMIN, note="how the file is read; stores and returns no cell"
    ),
    "PUT /onboarding/uploads/{session_id}/mapping": Route(
        Who.ADMIN, note="which column is which; stores and returns no cell"
    ),
    "POST /onboarding/uploads/{session_id}/rows/correct": Route(
        Who.ADMIN,
        _STAGED,
        ("create staging_rows",),
        prepare=_validated,
        body=lambda world: {
            "sheet": world.ids["sheet"],
            "row_number": 2,
            "cells": {"celular": "3101234568"},
        },
    ),
    "POST /onboarding/uploads/{session_id}/validate": Route(
        Who.ADMIN, _STAGED, ("create staging_rows",), prepare=_upload
    ),
    "GET /onboarding/uploads/{session_id}/rows": Route(
        Who.ADMIN, _STAGED, ("read staging_rows",), prepare=_validated
    ),
    "GET /onboarding/uploads/{session_id}/transform-log": Route(
        Who.ADMIN, _STAGED, ("read transform_log",), prepare=_validated
    ),
    # The rows that will not import, on the screen and as a file the clinic corrects.
    "GET /onboarding/uploads/{session_id}/errors": Route(
        Who.ADMIN,
        _STAGED,
        ("read staging_rows", "read transform_log"),
        prepare=_validated_with_a_doubt,
    ),
    "GET /onboarding/uploads/{session_id}/errors.xlsx": Route(
        Who.ADMIN,
        _STAGED,
        ("read staging_rows", "read transform_log"),
        prepare=_validated_with_a_doubt,
    ),
    "POST /onboarding/uploads/{session_id}/commit": Route(
        Who.ADMIN, "imported patients", ("create patients",), prepare=_validated
    ),
    # The same import, as the server's own pages: a developer's screen, synthetic data only.
    "GET /onboarding/uploads/{session_id}/review": Route(
        Who.ADMIN, _STAGED, ("read staging_rows",), prepare=_validated_with_a_doubt
    ),
    "POST /onboarding/uploads/{session_id}/review/rows/{row_number}": Route(
        Who.ADMIN,
        _STAGED,
        ("create staging_rows",),
        prepare=_validated_with_a_doubt,
        body=lambda world: {"sheet": world.ids["sheet"], "cell::celular": "3101234568"},
        form=True,
    ),
    "POST /onboarding/uploads/{session_id}/review/structure": Route(
        Who.ADMIN, note="how the file is read; stores and returns no cell"
    ),
    "POST /onboarding/uploads/{session_id}/review/validate": Route(
        Who.ADMIN, _STAGED, ("create staging_rows",), prepare=_upload
    ),
    "POST /onboarding/uploads/{session_id}/review/commit": Route(
        Who.ADMIN, "imported patients", ("create patients",), prepare=_validated
    ),
    "POST /onboarding/uploads/{session_id}/review/{sheet}": Route(
        Who.ADMIN, note="which column is which; stores and returns no cell"
    ),
    # ------------------------------------------------------------- surgical (M6)
    "GET /surgical/rooms": Route(Who.ADMIN, note="the clinic's operating rooms"),
    "POST /surgical/rooms": Route(
        Who.ADMIN,
        "the clinic's own configuration",
        ("update operating_rooms",),
        body=lambda _: {"name": "Quirófano 9"},
    ),
    "PUT /surgical/rooms/{room_id}": Route(
        Who.ADMIN,
        "the clinic's own configuration",
        ("update operating_rooms",),
        tested_in=f"{_SURGICAL}::test_rooms_and_roster_are_set_up_over_http",
    ),
    "PUT /surgical/anesthesiologists/{doctor_id}": Route(
        Who.ADMIN,
        "the clinic's own configuration",
        ("update anesthesiologists",),
        body=lambda _: {"active": True},
    ),
    "GET /surgical/surgeries": Route(
        Who.ADMIN,
        "surgeries with a room and a time, and their patients",
        ("read surgeries",),
        tested_in=f"{_SURGICAL}::test_an_emergency_is_recorded_and_completed_over_http",
    ),
    "POST /surgical/surgeries/{surgery_id}/complete": Route(
        Who.ADMIN,
        "a completed surgery and its patient",
        ("update surgeries",),
        tested_in=f"{_SURGICAL}::test_an_emergency_is_recorded_and_completed_over_http",
    ),
    "GET /surgical/anesthesiologists": Route(Who.ADMIN, note="the anaesthesiologist roster"),
    "GET /surgical/waitlist": Route(
        Who.ADMIN, "surgeries a patient is waiting for", ("read surgeries",), tested_in=_DATA_SWEEP
    ),
    "GET /surgical/surgeries/{surgery_id}": Route(
        Who.ADMIN,
        "a surgery: its patient, room and team",
        ("read surgeries",),
        tested_in=_DATA_SWEEP,
    ),
    "POST /surgical/surgeries": Route(
        Who.ADMIN,
        "a requested surgery and its patient",
        ("create surgeries",),
        tested_in=f"{_SURGICAL}::test_confirm_gate_over_http",
    ),
    "POST /surgical/surgeries/{surgery_id}/schedule": Route(
        Who.ADMIN,
        "a surgery's room, team and time",
        ("update surgeries",),
        tested_in=f"{_SURGICAL}::test_confirm_gate_over_http",
    ),
    "GET /surgical/approvals": Route(
        Who.STAFF,
        "the surgeries a doctor has still to approve, for that doctor only",
        ("read surgeries",),
        tested_in=_DATA_SWEEP,
    ),
    "POST /surgical/surgeries/{surgery_id}/approvals": Route(
        Who.STAFF,
        "an approval on a patient's surgery, by its own doctor only",
        ("update surgeries",),
        tested_in=f"{_SURGICAL}::test_confirm_gate_over_http",
    ),
    "POST /surgical/surgeries/{surgery_id}/confirm": Route(
        Who.ADMIN,
        "a confirmed surgery and its patient",
        ("update surgeries",),
        tested_in=f"{_SURGICAL}::test_confirm_gate_over_http",
    ),
    "POST /surgical/surgeries/{surgery_id}/cancel": Route(
        Who.ADMIN,
        "a cancelled surgery and its patient",
        ("update surgeries",),
        tested_in=f"{_SURGICAL}::test_a_cancelled_surgery_frees_its_room",
    ),
    "POST /surgical/surgeries/{surgery_id}/checklist": Route(
        Who.ADMIN,
        "a surgery's supplies checklist",
        ("update surgeries",),
        tested_in=f"{_SURGICAL}::test_confirm_gate_over_http",
    ),
    # ------------------------------------------------------------- wellness (M7)
    "GET /wellness/checkins": Route(
        Who.ADMIN,
        "scheduled check-ins and their patients",
        ("read wellness_checkins",),
        tested_in=_DATA_SWEEP,
    ),
    "POST /wellness/checkins": Route(
        Who.ADMIN,
        "a scheduled check-in for a patient",
        ("create wellness_checkins",),
        tested_in=f"{_WELLNESS}::test_schedule_list_and_cancel_over_http",
    ),
    "POST /wellness/checkins/{checkin_id}/cancel": Route(
        Who.ADMIN,
        "a cancelled check-in for a patient",
        ("update wellness_checkins",),
        tested_in=f"{_WELLNESS}::test_schedule_list_and_cancel_over_http",
    ),
    # ------------------------------------------------------------ documents (M8)
    "GET /documents": Route(
        Who.ADMIN, "scanned clinical records", ("read documents",), tested_in=_DATA_SWEEP
    ),
    "GET /documents/{document_id}": Route(
        Who.ADMIN, "one scanned record's metadata", ("read documents",), tested_in=_DATA_SWEEP
    ),
    "GET /documents/{document_id}/matches": Route(
        Who.ADMIN,
        "patients a scanned record may belong to",
        ("read documents",),
        tested_in=_DATA_SWEEP,
    ),
    "GET /documents/{document_id}/content": Route(
        Who.ADMIN, "a scanned record's decrypted bytes", ("read documents",), tested_in=_DATA_SWEEP
    ),
    "POST /documents": Route(
        Who.ADMIN,
        "an uploaded scanned record",
        ("create documents",),
        tested_in=f"{_DOCUMENTS}::test_upload_ocr_match_and_link_over_http",
    ),
    "DELETE /documents/{document_id}": Route(
        Who.ADMIN,
        "an erased scanned record, and why",
        ("delete documents",),
        tested_in=f"{_DOCUMENTS}::test_a_document_is_deleted_with_a_reason_that_stays_in_the_log",
    ),
    "POST /documents/{document_id}/ocr": Route(
        Who.ADMIN,
        "a scanned page disclosed to the OCR engine",
        ("disclose documents",),
        tested_in=f"{_DOCUMENTS}::test_upload_ocr_match_and_link_over_http",
    ),
    "POST /documents/{document_id}/link": Route(
        Who.ADMIN,
        "a scanned record linked to a patient",
        ("update documents",),
        tested_in=f"{_DOCUMENTS}::test_upload_ocr_match_and_link_over_http",
    ),
    "POST /documents/{document_id}/index": Route(
        Who.ADMIN,
        "a handwritten record's staff-entered index fields",
        ("update documents",),
        tested_in=f"{_DOCUMENTS}::test_handwritten_index_fields_over_http",
    ),
    # --------------------------------------------------------- telemedicine (M9)
    "GET /telemedicine/sessions": Route(
        Who.ADMIN,
        "telemedicine sessions and their patients",
        ("read telemedicine_sessions",),
        tested_in=_DATA_SWEEP,
    ),
    "GET /telemedicine/sessions/{session_id}": Route(
        Who.ADMIN,
        "one telemedicine session's patient",
        ("read telemedicine_sessions",),
        tested_in=_DATA_SWEEP,
    ),
    "POST /telemedicine/sessions": Route(
        Who.ADMIN,
        "a telemedicine session on a confirmed appointment",
        ("create telemedicine_sessions",),
        tested_in=f"{_TELEMEDICINE}::test_enable_join_and_complete_over_http",
    ),
    "POST /telemedicine/sessions/{session_id}/complete": Route(
        Who.ADMIN,
        "a closed telemedicine session",
        ("update telemedicine_sessions",),
        tested_in=f"{_TELEMEDICINE}::test_enable_join_and_complete_over_http",
    ),
    # The join link carries no session: the token is the authority. It redirects to
    # the provider's room within the time box and audits the disclosure at runtime.
    "GET /telemedicine/join/{clinic_id}/{token}": Route(
        Who.PUBLIC,
        "the video room of a patient's consultation, to whoever holds the link",
        ("disclose telemedicine_sessions",),
        tested_in=f"{_TELEMEDICINE}::test_both_sides_get_a_valid_time_boxed_link",
    ),
}


async def _with_a_phone_of_their_own(session: AsyncSession, graph: Graph) -> None:
    """A patient the agent can recognise: the first one shares their phone, which it refuses."""
    patient = Patient(
        clinic_id=graph.clinic_id,
        document_type=DocumentType.CC,
        document_number="7766554433",
        document_number_bidx=blind_index("7766554433"),
        given_names="Beatriz",
        family_names="Núñez Peña",
        phone_e164=OWN_PHONE,
        phone_e164_bidx=blind_index(OWN_PHONE),
    )
    session.add(patient)
    await session.flush()
    booking = appointment(graph, at(8, 9))
    booking.patient_id = patient.id
    session.add_all(
        [
            booking,
            PhoneBinding(
                clinic_id=graph.clinic_id,
                phone_e164_bidx=blind_index(OWN_PHONE),
                patient_id=patient.id,
                relationship_kind=BindingRelationship.SELF,
            ),
            Consent(
                clinic_id=graph.clinic_id,
                patient_id=patient.id,
                purpose=ConsentPurpose.APPOINTMENT_MESSAGING,
                channel=ConsentChannel.WHATSAPP,
                granted_at=at(1, 8),
                evidence_kind=EvidenceKind.WRITTEN,
                policy_version="test-v1",
            ),
        ]
    )
    await session.flush()


@pytest.fixture
async def world(session: AsyncSession, client: TestClient) -> World:
    graph = await create_graph(session, hours=True)
    appointment_id = await add_patient_records(session, graph)
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    yesterday = dt.datetime.now(tz=BOGOTA).replace(hour=9, minute=0, second=0, microsecond=0)
    past = appointment(graph, yesterday - dt.timedelta(days=1), status=AppointmentStatus.COMPLETED)
    late = appointment(graph, yesterday - dt.timedelta(days=1, hours=-2))
    hold = appointment(graph, at(7, 9), status=AppointmentStatus.HOLD)
    hold.expires_at = dt.datetime.now(tz=BOGOTA) + dt.timedelta(minutes=15)
    case = Escalation(
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        reason=EscalationReason.NO_ACCEPTABLE_SLOT,
        status=EscalationStatus.OPEN,
        detail_es="No hay citas disponibles que el paciente pueda tomar.",
        context={},
    )
    outside_hours = appointment(graph, at(9, 23))
    session.add_all([past, late, hold, case, outside_hours])
    await session.flush()
    await _with_a_phone_of_their_own(session, graph)
    await session.commit()
    ids = {
        "patient_id": graph.patient_id,
        "appointment_id": appointment_id,
        "doctor_id": graph.doctor_id,
        "escalation_id": case.id,
        "hold_id": hold.id,
        "late_id": late.id,
        "user_id": graph.staff.id,
        "topic": "confirmation",
    }
    return World(graph=graph, client=client, ids={k: str(v) for k, v in ids.items()})


def _call(world: World, name: str) -> Response:
    route = ROUTES[name]
    method, template = name.split(" ", 1)
    path = template.format(**world.ids)
    body = {"data" if route.form else "json": route.body(world)} if route.body else {}
    return world.client.request(method, path, params=route.params, **body)


async def _check(session: AsyncSession, world: World, name: str) -> None:
    """Call it as the least privileged account it is for, and read what it left behind."""
    route = ROUTES[name]
    account = world.graph.staff if route.who is Who.STAFF else world.graph.admin
    sign_in(world.client, account)
    if route.prepare:
        route.prepare(world)
    before = await session.scalar(select(func.coalesce(func.max(AccessLogEntry.id), 0)))
    answer = _call(world, name)
    assert answer.status_code < 400, (name, answer.status_code, answer.text[:300])
    entries = list(
        await session.scalars(select(AccessLogEntry).where(AccessLogEntry.id > (before or 0)))
    )
    left = {f"{entry.action} {entry.resource}" for entry in entries}
    assert left >= set(route.audit), f"{name} left {sorted(left) or 'no entry'}"
    for entry in entries:
        assert entry.clinic_id == world.graph.clinic_id, name
        assert entry.outcome is None, name
        if entry.actor_kind == "staff":
            assert entry.actor_id == str(account.id), name


def _existing() -> set[str]:
    return {
        f"{method} {route.path}"
        for route in iter_route_contexts(create_app().routes)
        if isinstance(route.original_route, APIRoute)
        for method in route.methods or ()
    }


def test_every_route_is_listed_and_every_listed_route_exists() -> None:
    assert _existing() == set(ROUTES)


def test_a_route_with_somebodys_data_says_which_entry_it_leaves() -> None:
    root = Path(__file__).parents[1]
    for name, route in ROUTES.items():
        assert bool(route.data) == bool(route.audit), name
        if route.tested_in:
            file, _, test = route.tested_in.partition("::")
            [found] = root.rglob(Path(file).name)
            assert f"def {test}(" in found.read_text(encoding="utf-8"), name
        elif not route.data:
            assert route.note, f"{name}: say what it serves, so the report can"


_READS = [n for n, r in ROUTES.items() if r.audit and not r.tested_in and n.startswith("GET ")]
_WRITES = [n for n, r in ROUTES.items() if r.audit and not r.tested_in and n not in _READS]


async def test_every_read_of_somebodys_data_is_recorded(
    session: AsyncSession, world: World
) -> None:
    problems = []
    for name in _READS:
        try:
            await _check(session, world, name)
        except AssertionError as problem:
            problems.append(str(problem))
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("name", _WRITES)
async def test_every_change_to_somebodys_data_is_recorded(
    session: AsyncSession, world: World, name: str
) -> None:
    await _check(session, world, name)


async def test_a_file_leaves_an_entry_when_it_arrives(session: AsyncSession, world: World) -> None:
    sign_in(world.client, world.graph.admin)
    for path in ("/onboarding/uploads", "/onboarding/upload"):
        before = await _entries(session, "create", "import_sessions")
        answer = world.client.post(path, files={"file": ("a.csv", CSV)})
        assert answer.status_code < 400, answer.text
        assert await _entries(session, "create", "import_sessions") == before + 1, path


async def _entries(session: AsyncSession, action: str, resource: str) -> int:
    found = await session.scalar(
        select(func.count())
        .select_from(AccessLogEntry)
        .where(AccessLogEntry.action == action, AccessLogEntry.resource == resource)
    )
    return found or 0


def test_reception_is_refused_everything_that_is_for_the_administrator(world: World) -> None:
    sign_in(world.client, world.graph.staff)
    for name, route in ROUTES.items():
        if route.who is not Who.ADMIN:
            continue
        method, path = name.split(" ", 1)
        while "{" in path:
            start, end = path.index("{"), path.index("}")
            path = path[:start] + str(uuid.uuid4()) + path[end + 1 :]
        assert world.client.request(method, path).status_code == 403, name


def report() -> str:
    """The audit log coverage report (Rev4, M5 deliverable)."""
    lines = [
        "| Route | Who may call it | Whose data | Audit entry |",
        "|---|---|---|---|",
    ]
    for name, route in ROUTES.items():
        entry = ", ".join(f"`{a}`" for a in route.audit) or f"none: {route.note}"
        lines.append(f"| `{name}` | {route.who} | {route.data or '-'} | {entry} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
