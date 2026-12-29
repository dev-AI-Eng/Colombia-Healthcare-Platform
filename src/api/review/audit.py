"""The audit log, for the clinic's administrator. Reading it is itself recorded.

An administrator sees their own clinic's entries. The hash chain is one for the whole
platform, so `verify` covers every clinic: it returns counts and entry numbers, nothing
about anybody.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, time, timedelta
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from src.accounts import service as accounts
from src.api.dependencies import AdminDep, Day, PageDep, SessionDep, download
from src.api.review.export_i18n import set_export_locale, t, tr
from src.api.review.schemas import AuditEntryOut, ChainVerificationOut, Page, to_page
from src.audit import service as audit
from src.audit.context import DENIED, AccessAction, ActorKind
from src.audit.models import AccessLogEntry
from src.audit.service import EntryFilter, Extent
from src.core.tabular import Cell, to_csv, to_xlsx
from src.core.timezones import BOGOTA
from src.exports.service import REASON_ES
from src.registry import repository as registry
from src.registry.models import Patient

router = APIRouter()

ANCHOR_DAMAGED: Final = (
    "Una de las constancias externas de la bitácora está dañada, así que no se pudo comparar."
)


def entry_filter(
    admin: AdminDep,
    date_from: Annotated[
        Day | None, Query(description="First Bogotá calendar day to include")
    ] = None,
    date_to: Annotated[Day | None, Query(description="Last Bogotá calendar day to include")] = None,
    action: AccessAction | None = None,
    actor_kind: ActorKind | None = None,
    user_id: Annotated[uuid.UUID | None, Query(description="One account's entries")] = None,
    patient_id: uuid.UUID | None = None,
    resource: Annotated[str | None, Query(max_length=64)] = None,
) -> EntryFilter:
    """What the screen and its download both take, so the two cannot disagree."""
    return EntryFilter(
        clinic_id=admin.clinic_id,
        patient_id=patient_id,
        action=action.value if action else None,
        resource=resource,
        actor_kind=actor_kind.value if actor_kind else None,
        actor_id=str(user_id) if user_id else None,
        occurred_from=datetime.combine(date_from, time.min, tzinfo=BOGOTA) if date_from else None,
        occurred_before=(
            datetime.combine(date_to + timedelta(days=1), time.min, tzinfo=BOGOTA)
            if date_to
            else None
        ),
    )


EntryFilterDep = Annotated[EntryFilter, Depends(entry_filter)]


async def _describe(
    session: SessionDep,
    clinic_id: uuid.UUID,
    entries: Sequence[AccessLogEntry],
    *,
    actors: dict[str, str],
    patients: dict[uuid.UUID, Patient],
) -> list[AuditEntryOut]:
    """Entries with the names a person needs: whose account, and which patient (masked).

    `patients` keeps who was already looked up, because a log is about the same people over
    and over, and each name is decrypted.
    """
    named = {entry.patient_id for entry in entries if entry.patient_id}
    patients.update(
        await registry.patients_by_id(
            session, clinic_id=clinic_id, patient_ids=named - patients.keys()
        )
    )
    return [AuditEntryOut.build(entry, actors=actors, patients=patients) for entry in entries]


@router.get("/audit-log", response_model=Page[AuditEntryOut])
async def list_audit_log(
    session: SessionDep, admin: AdminDep, page: PageDep, filters: EntryFilterDep
) -> Page[AuditEntryOut]:
    """Entries newest first, as they stood before this request's own entry was added."""
    result = await audit.list_entries(session, page=page, filters=filters)
    who = await accounts.names(session, clinic_id=admin.clinic_id)
    return to_page(
        result,
        await _describe(session, admin.clinic_id, result.items, actors=who, patients={}),
    )


# ------------------------------------------------------------------------ the download

#: A sheet somebody can still open. Past it the answer is no, never the first so many.
MOST_ROWS: Final = 50_000
TOO_MANY: Final = (
    "Hay {total} registros y un archivo admite hasta {most}. Pida un rango de fechas más corto."
)
TOO_MANY_EN: Final = (
    "There are {total} records and a file holds up to {most}. Ask for a shorter date range."
)

HEADINGS: Final[tuple[str, ...]] = (
    "Fecha y hora (Colombia)",
    "Acción",
    "Sobre qué",
    "Quién",
    "Tipo de actor",
    "Paciente",
    "Resultado",
    "Datos completos",
    "Detalle",
    "No. de registro",
)
_IN_FULL: Final = HEADINGS.index("Datos completos")

ACTION_ES: Final = {
    AccessAction.READ: "Consulta",
    AccessAction.CREATE: "Creación",
    AccessAction.UPDATE: "Cambio",
    AccessAction.DELETE: "Eliminación",
    AccessAction.DISCLOSE: "Revelación",
    AccessAction.SIGN_IN: "Inicio de sesión",
    AccessAction.SIGN_OUT: "Cierre de sesión",
    AccessAction.EXPORT_REQUEST: "Exportación pedida",
    AccessAction.EXPORT_APPROVE: "Exportación aprobada",
    AccessAction.EXPORT_REJECT: "Exportación rechazada",
    AccessAction.EXPORT_GENERATE: "Exportación generada",
    AccessAction.EXPORT_DOWNLOAD: "Exportación descargada",
}
ACTOR_KIND_ES: Final = {
    ActorKind.STAFF: "Personal",
    ActorKind.SYSTEM: "Sistema",
    ActorKind.AGENT: "Agente",
    ActorKind.PATIENT: "Paciente",
}
#: The programs that act on their own.
ACTOR_ES: Final = {
    "exports": "Generación de exportaciones",
    "no_response_ladder": "Seguimiento de recordatorios sin respuesta",
    "operator": "Operador de la plataforma",
    "reminder_dispatcher": "Envío de recordatorios",
    "seeder": "Datos de prueba",
    "sweeper": "Tareas automáticas",
    "wellness_dispatcher": "Envío de chequeos de bienestar",
    "video_link_sender": "Envío de enlaces de video",
    "whatsapp_agent": "Agente de WhatsApp",
}
RESOURCE_ES: Final = {
    "admin_route": "Sección de administración",
    "anesthesiologists": "Equipo de anestesiología",
    "appointment_messages": "Mensaje enviado por el personal",
    "appointment_overrides": "Cita fuera del horario",
    "appointments": "Citas",
    "audit_log": "Bitácora de accesos",
    "availability_exceptions": "Excepciones del horario de un médico",
    "clinic_protocols": "Protocolos de la clínica",
    "clinic_settings": "Configuración de la clínica",
    "clinics": "Clínica",
    "consents": "Autorizaciones",
    "conversation_turns": "Conversación",
    "data_exports": "Exportación de datos completos",
    "documents": "Documentos escaneados",
    "escalations": "Casos pendientes",
    "import_sessions": "Archivo importado",
    "offer_rounds": "Fechas ofrecidas",
    "operating_rooms": "Quirófanos",
    "patients": "Pacientes",
    "phone_bindings": "Teléfonos de contacto",
    "reports": "Reportes",
    "staging_rows": "Filas de un archivo importado",
    "surgeries": "Cirugías",
    "telemedicine_sessions": "Sesiones de telemedicina",
    "transform_log": "Conversiones de un archivo importado",
    "users": "Cuentas del personal",
    "voice_notes": "Notas de voz",
    "wellness_checkins": "Chequeos de bienestar",
}
#: Which report, after the `/` in `reports/<view>`.
REPORT_ES: Final = {
    "appointments": "detalle de citas",
    "doctors": "por médico",
    "follow-up": "seguimiento",
    "punctuality": "puntualidad",
    "roi": "retorno de la inversión",
    "summary": "resumen",
    "zones": "por zona",
}


DETAIL_ES: Final = {
    "authorization_confirmed": "autorización del paciente confirmada",
    "case": "caso",
    "changed": "cambió",
    "doctor": "médico",
    "ends_on": "citas hasta",
    "event": "hecho",
    "export": "exportación",
    "factor": "no era correcto",
    "format": "formato",
    "locked": "cuenta bloqueada",
    "matches": "resultados",
    "reason_code": "motivo",
    "requested_by": "pedida por",
    "role": "rol",
    "row_count": "registros",
    "rows": "filas",
    "scans_erased": "documentos escaneados eliminados",
    "search": "búsqueda por",
    "second_approver": "aprobada por",
    "sha256": "huella del archivo",
    "starts_on": "citas desde",
    "ticket_reference": "referencia",
    "verified_by": "verificado por",
}
WORDS_ES: Final = {
    # What happened to an account
    "access_restored": "acceso restablecido por el operador",
    "activated": "cuenta activada",
    "clinic_admin": "administración",
    "code": "código",
    "disabled": "cuenta cerrada",
    "doctor_linked": "cuenta vinculada a un médico",
    "doctor_unlinked": "cuenta desvinculada de un médico",
    "enabled": "cuenta reabierta",
    "invited": "cuenta creada",
    "password": "contraseña",
    "reset": "acceso restablecido",
    "staff": "personal",
    # Why a patient or a scanned document was deleted
    "duplicate": "duplicado",
    "registered_by_mistake": "registrado por error",
    "retention_expired": "venció el plazo de conservación",
    "suppression_request": "solicitud de supresión del paciente",
    "uploaded_by_mistake": "subido por error",
    # What was shown, searched or changed
    "appointment": "cita",
    "arrive_minutes_early": "minutos de anticipación",
    "audio": "audio",
    "authored_text": "texto redactado",
    "birth_date": "fecha de nacimiento",
    "document_number": "documento",
    "document_type": "tipo de documento",
    "doctor_email": "correo del médico",
    "doctor_link": "enlace del médico",
    "email": "correo",
    "eps": "EPS",
    "export_second_approver": "segunda aprobación de exportaciones",
    "family_names": "apellidos",
    "given_names": "nombres",
    "locations": "direcciones",
    "message_kind": "tipo de mensaje",
    "municipality_divipola": "municipio",
    "name": "nombre",
    "neighborhood": "barrio",
    "patient_email": "correo del paciente",
    "patient_link": "enlace del paciente",
    "phone": "teléfono",
    "phone_e164": "teléfono",
    "reply": "respuesta",
    "resolution_note": "nota de cierre",
    "revoked_at": "revocación",
    "secondary_contact_name": "nombre del segundo contacto",
    "secondary_contact_phone": "teléfono del segundo contacto",
    "sms_enabled": "mensajes de texto (SMS)",
    "status": "estado",
    "whatsapp_phone_number_id": "número de WhatsApp",
    **{reason.value: label.lower() for reason, label in REASON_ES.items()},
}


def _in_full(entry: AuditEntryOut) -> str | None:
    """For the entries about identifiers without a mask, which is what whoever audits looks
    for first: a contact shown to a person, and every step of an export."""
    if entry.action == AccessAction.DISCLOSE:
        about = entry.processor is None
    else:
        about = entry.resource == "data_exports" and entry.action != AccessAction.READ
    if not about:
        return None
    return tr("Intento denegado", "Denied attempt") if entry.outcome == DENIED else tr("Sí", "Yes")


def _stands_out(row: Sequence[Cell]) -> bool:
    # The cover is narrower; the header row is excluded by identity where this is used.
    return len(row) == len(HEADINGS) and row[_IN_FULL] is not None


def _detail(entry: AuditEntryOut, words: Mapping[str, str]) -> str:
    """`words` also has the name of each account, for the details that name one by its id."""

    def say(value: object) -> str:
        if isinstance(value, bool):
            return tr("sí", "yes") if value else "no"
        return ", ".join(t(words.get(word, word)) or word for word in str(value).split(", "))

    said = [
        f"{t(DETAIL_ES.get(key, key))}: {say(value)}"
        for key, value in (entry.detail or {}).items()
        if value is not None
    ]
    if entry.processor:
        said.append(f"{tr('enviado a', 'sent to')}: {entry.processor} ({entry.processor_model})")
    if entry.fields_disclosed:
        said.append(f"{tr('datos', 'data')}: {say(', '.join(entry.fields_disclosed))}")
    return "; ".join(said)


def _report(view: str) -> str:
    """`summary`, or `summary.xlsx` when it left as a file."""
    name, _, file = view.partition(".")
    return (t(REPORT_ES.get(name, name)) or name) + (f" ({file.upper()})" if file else "")


def _row(entry: AuditEntryOut, words: Mapping[str, str]) -> tuple[Cell, ...]:
    resource, _, view = entry.resource.partition("/")
    patient = entry.patient_name and f"{entry.patient_name} ({entry.patient_document_masked})"
    return (
        f"{entry.occurred_at.astimezone(BOGOTA):%Y-%m-%d %H:%M:%S}",
        t(ACTION_ES[AccessAction(entry.action)]),
        (t(RESOURCE_ES.get(resource, resource)) or resource)
        + (f": {_report(view)}" if view else ""),
        entry.actor_name or t(ACTOR_ES.get(entry.actor_id or "", entry.actor_id)),
        t(ACTOR_KIND_ES[ActorKind(entry.actor_kind)]),
        patient or (str(entry.patient_id) if entry.patient_id else None),
        tr("Denegada", "Denied") if entry.outcome == DENIED else tr("Realizada", "Completed"),
        _in_full(entry),
        _detail(entry, words),
        entry.id,
    )


async def _cover(
    session: SessionDep,
    admin: AdminDep,
    filters: EntryFilter,
    extent: Extent,
    who: Mapping[str, str],
) -> list[tuple[Cell, ...]]:
    """What was asked for, by whom, and the state of the chain it came from."""
    clinic = await registry.get_clinic(session, admin.clinic_id)
    chosen: list[tuple[str, Cell]] = []
    if filters.occurred_from:
        chosen.append((tr("Desde", "From"), f"{filters.occurred_from:%Y-%m-%d}"))
    if filters.occurred_before:
        chosen.append(
            (tr("Hasta", "To"), f"{filters.occurred_before - timedelta(days=1):%Y-%m-%d}")
        )
    if filters.action:
        chosen.append((tr("Acción", "Action"), t(ACTION_ES[AccessAction(filters.action)])))
    if filters.actor_kind:
        chosen.append(
            (tr("Tipo de actor", "Actor type"), t(ACTOR_KIND_ES[ActorKind(filters.actor_kind)]))
        )
    if filters.actor_id:
        chosen.append((tr("Cuenta", "Account"), who.get(filters.actor_id, filters.actor_id)))
    if filters.patient_id:
        chosen.append((tr("Paciente", "Patient"), str(filters.patient_id)))
    if filters.resource:
        chosen.append(
            (tr("Sobre qué", "On what"), t(RESOURCE_ES.get(filters.resource, filters.resource)))
        )
    none_chosen: list[tuple[str, Cell]] = [(tr("ninguno", "none"), None)]
    return [
        (tr("Bitácora de accesos", "Access log"), None),
        (tr("Clínica", "Clinic"), clinic.name if clinic else None),
        *((f"{tr('Filtro', 'Filter')}: {name}", value) for name, value in chosen or none_chosen),
        (tr("Generado por", "Generated by"), admin.full_name),
        (tr("Generado el", "Generated on"), f"{datetime.now(BOGOTA):%Y-%m-%d %H:%M}"),
        (tr("Registros", "Records"), extent.total),
        (tr("Último registro de la cadena", "Last record in the chain"), extent.head_id),
        (tr("Huella de ese registro", "Fingerprint of that record"), extent.head_hash.hex()),
    ]


@router.get(
    "/audit-log/export",
    response_class=Response,
    summary="The same entries as a file, with a cover that says where they came from",
    responses={422: {"description": "More entries than one file takes."}},
)
async def export_audit_log(
    session: SessionDep,
    admin: AdminDep,
    filters: EntryFilterDep,
    file_format: Annotated[Literal["xlsx", "csv"], Query(alias="format")] = "xlsx",
    locale: Annotated[Literal["es", "en"], Query()] = "es",
) -> Response:
    set_export_locale(locale)
    extent = await audit.extent(session, filters)
    if extent.total > MOST_ROWS:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            tr(TOO_MANY, TOO_MANY_EN).format(total=extent.total, most=MOST_ROWS),
        )
    who = await accounts.names(session, clinic_id=admin.clinic_id)
    words = {**WORDS_ES, **who}
    head = tuple(t(cell) for cell in HEADINGS)
    rows: list[tuple[Cell, ...]] = [head]
    patients: dict[uuid.UUID, Patient] = {}
    async for entries in audit.entries_up_to(session, filters, head_id=extent.head_id):
        described = await _describe(
            session, admin.clinic_id, entries, actors=who, patients=patients
        )
        rows.extend(_row(entry, words) for entry in described)
    cover = await _cover(session, admin, filters, extent, who)
    await audit.record_access(
        session,
        AccessAction.EXPORT_GENERATE,
        audit.Access(
            resource="audit_log",
            patient_id=filters.patient_id,
            detail={"row_count": extent.total, "format": file_format},
        ),
    )
    if file_format == "csv":
        content = to_csv([*cover, (), *rows])
    else:
        sheets = {tr("Portada", "Cover"): cover, tr("Registros", "Records"): rows}
        content = await asyncio.to_thread(
            to_xlsx, sheets, marked=lambda row: row is not head and _stands_out(row)
        )
    return download(content, name=f"bitacora_{datetime.now(BOGOTA):%Y-%m-%d}.{file_format}")


@router.get("/audit-log/verify", response_model=ChainVerificationOut)
async def verify_audit_log(session: SessionDep) -> ChainVerificationOut:
    """Recompute the keyed hash chain and compare it with the anchors.

    `first_broken_id` names the first entry that was altered, or before which an
    entry was removed or inserted. `truncated_after_id` names the entry the
    newest anchor witnessed when the log no longer matches it, which is how
    removal of the newest entries is caught. `rewritten_at_id` names the oldest
    entry an external anchor disagrees with, which is how a log rewritten from
    end to end is caught. `ends_before_id` is an entry it witnessed after the last
    one here. `intact` is true only when none is set, and entries
    written since the last anchor are not yet covered; see src/audit/service.py.
    """
    try:
        verification = await audit.verify_chain(session)
    except ValueError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, ANCHOR_DAMAGED) from error
    await audit.record_access(
        session, AccessAction.READ, audit.Access(resource="audit_log", resource_id="verify")
    )
    return ChainVerificationOut.build(verification)
