"""The controlled export of patient identifiers in full (ADR-13).

An administrator asks for one range of dates, says why, and proves again who they are; in a
clinic that wants it, a second administrator approves. The file is made afterwards, kept
encrypted, and handed over once, through a link that lasts minutes. Every step is an entry in
the audit log, and so is every patient whose data went into a file.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import hmac
import secrets
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Final

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts import service as accounts
from src.accounts.models import User
from src.accounts.service import CurrentUser
from src.audit.context import AccessAction, ActorKind, AuditContext, audit_context
from src.audit.service import Access, record_access, record_accesses
from src.core.colombian_ids import age_on
from src.core.crypto import decrypt_bytes, encrypt_bytes
from src.core.db import get_sessionmaker
from src.core.logging import get_logger
from src.core.pagination import PageRequest, PageResult, fetch_page
from src.core.tabular import Cell, to_csv, to_xlsx
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.exports.models import DataExport, ExportFormat, ExportReason, ExportStatus
from src.registry.models import Clinic, Patient
from src.scheduling.models import Appointment, AppointmentStatus

log = get_logger(__name__)

RESOURCE: Final = "data_exports"
#: The clinic setting that makes an export wait for a second administrator.
SECOND_APPROVER_SETTING: Final = "export_second_approver"

APPROVAL_LIFETIME: Final = dt.timedelta(days=7)
FILE_LIFETIME: Final = dt.timedelta(hours=24)
LINK_LIFETIME: Final = dt.timedelta(minutes=15)
#: How long before a request its approver must have been using their own second factor. An
#: administrator can reset a colleague's account, or invite one, and gets the link: without
#: this they could approve their own request with it the same day. Whoever is locked out by
#: such a reset has these days to notice.
APPROVER_SETTLED: Final = dt.timedelta(days=3)

#: What a patient's entry in the log says left the system in full.
FIELDS: Final = ("name", "document_number", "phone_e164", "email")
#: The log is one chain with one lock. Released every so many entries, it never holds up the
#: rest of the platform for as long as a large file would take.
_ENTRIES_AT_ONCE: Final = 200

HEADINGS: Final[tuple[Cell, ...]] = (
    "Nombre completo",
    "Tipo de documento",
    "Número de documento",
    "Teléfono",
    "Correo",
    "Menor de edad",
    "Citas",
)
REASON_ES: Final = {
    ExportReason.PATIENT_REQUEST: "Solicitud del paciente",
    ExportReason.AUTHORITY_REQUEST: "Solicitud de una autoridad",
    ExportReason.SYSTEM_MIGRATION: "Cambio de sistema",
    ExportReason.CONTINUITY_OF_CARE: "Continuidad de la atención",
    ExportReason.INTERNAL_AUDIT: "Auditoría interna",
    ExportReason.OTHER: "Otro",
}
STATUS_ES: Final = {
    AppointmentStatus.SCHEDULED: "agendada",
    AppointmentStatus.CONFIRMED: "confirmada",
    AppointmentStatus.CHECKED_IN: "en sala",
    AppointmentStatus.COMPLETED: "atendida",
    AppointmentStatus.NO_SHOW: "no asistió",
    AppointmentStatus.CANCELLED: "cancelada",
    AppointmentStatus.RESCHEDULED: "reprogramada",
}


class ExportError(Exception):
    """Something the person can act on, in their words."""

    def __init__(self, detail_es: str) -> None:
        super().__init__(detail_es)
        self.detail_es = detail_es


def _access(export: DataExport) -> Access:
    """What each step says in the log. The justification stays in the row: it is free text, so
    it may name the patient, and an entry in the log can never be corrected."""
    return Access(
        resource=RESOURCE,
        resource_id=str(export.id),
        detail={
            "reason_code": export.reason_code.value,
            "ticket_reference": export.ticket_reference,
            "starts_on": export.starts_on.isoformat(),
            "ends_on": export.ends_on.isoformat(),
            "format": export.format.value,
            "requested_by": str(export.requested_by),
            "second_approver": str(export.decided_by) if export.decided_by else None,
            "row_count": export.row_count,
            "sha256": export.sha256,
        },
    )


async def expire(session: AsyncSession, *, clinic_id: uuid.UUID, now: dt.datetime) -> None:
    """Close what ran out of time and erase its file."""
    await session.execute(
        update(DataExport)
        .where(
            DataExport.clinic_id == clinic_id,
            DataExport.expires_at <= now,
            DataExport.status.in_(
                (ExportStatus.PENDING_APPROVAL, ExportStatus.APPROVED, ExportStatus.READY)
            ),
        )
        .values(
            status=ExportStatus.EXPIRED, content=None, link_token_hash=None, link_expires_at=None
        )
    )


async def _locked(
    session: AsyncSession, *, clinic_id: uuid.UUID, export_id: uuid.UUID, now: dt.datetime
) -> DataExport | None:
    """One export of this clinic, held until the transaction ends so a file is handed over
    once however many ask."""
    await expire(session, clinic_id=clinic_id, now=now)
    found: DataExport | None = await session.scalar(
        select(DataExport)
        .where(DataExport.clinic_id == clinic_id, DataExport.id == export_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    return found


async def list_exports(
    session: AsyncSession, *, clinic_id: uuid.UUID, page: PageRequest, now: dt.datetime
) -> PageResult[DataExport]:
    await expire(session, clinic_id=clinic_id, now=now)
    await record_access(session, AccessAction.READ, Access(resource=RESOURCE))
    statement = (
        select(DataExport)
        .where(DataExport.clinic_id == clinic_id)
        .order_by(DataExport.requested_at.desc(), DataExport.id)
    )
    rows, total = await fetch_page(session, statement, page)
    return PageResult(
        items=[row[0] for row in rows], total=total, limit=page.limit, offset=page.offset
    )


async def request(
    session: AsyncSession,
    user: CurrentUser,
    *,
    starts_on: dt.date,
    ends_on: dt.date,
    file_format: ExportFormat,
    reason_code: ExportReason,
    justification: str,
    ticket_reference: str,
    now: dt.datetime,
) -> DataExport:
    """Ask for a file. The caller has just checked the person's password and code."""
    clinic = await session.get_one(Clinic, user.clinic_id)
    needs_approval = clinic.settings.get(SECOND_APPROVER_SETTING) is True
    if needs_approval and await accounts.active_admins(session, clinic_id=clinic.id) < 2:
        raise ExportError(
            "Su clínica pide que otra persona de la administración apruebe cada exportación, y "
            "no hay otra cuenta de administración activa. Cree una en Usuarios."
        )
    export = DataExport(
        clinic_id=user.clinic_id,
        requested_by=user.id,
        requested_at=now,
        starts_on=starts_on,
        ends_on=ends_on,
        format=file_format,
        reason_code=reason_code,
        justification=justification,
        ticket_reference=ticket_reference,
        status=ExportStatus.PENDING_APPROVAL if needs_approval else ExportStatus.APPROVED,
        expires_at=now + (APPROVAL_LIFETIME if needs_approval else FILE_LIFETIME),
    )
    session.add(export)
    await session.flush()
    await record_access(session, AccessAction.EXPORT_REQUEST, _access(export))
    return export


async def may_approve(session: AsyncSession, user: CurrentUser, export: DataExport) -> bool:
    """Whether this administrator's sign-in is older than the request by enough."""
    since = await session.scalar(
        select(User.totp_confirmed_at).where(User.clinic_id == user.clinic_id, User.id == user.id)
    )
    return since is not None and since <= export.requested_at - APPROVER_SETTLED


async def decide(
    session: AsyncSession,
    user: CurrentUser,
    export_id: uuid.UUID,
    *,
    approve: bool,
    now: dt.datetime,
) -> DataExport | None:
    """Approve or reject somebody else's request. The database refuses one's own as well."""
    export = await _locked(session, clinic_id=user.clinic_id, export_id=export_id, now=now)
    if export is None:
        return None
    if export.status is not ExportStatus.PENDING_APPROVAL:
        raise ExportError("Esta solicitud ya no está esperando aprobación.")
    export.decided_by = user.id
    export.decided_at = now
    export.status = ExportStatus.APPROVED if approve else ExportStatus.REJECTED
    export.expires_at = now + FILE_LIFETIME if approve else None
    await session.flush()
    action = AccessAction.EXPORT_APPROVE if approve else AccessAction.EXPORT_REJECT
    await record_access(session, action, _access(export))
    return export


async def find(
    session: AsyncSession, *, clinic_id: uuid.UUID, export_id: uuid.UUID
) -> DataExport | None:
    found: DataExport | None = await session.scalar(
        select(DataExport).where(DataExport.clinic_id == clinic_id, DataExport.id == export_id)
    )
    return found


@dataclass(frozen=True, slots=True)
class Link:
    token: str
    expires_at: dt.datetime


async def new_link(
    session: AsyncSession, user: CurrentUser, export_id: uuid.UUID, *, now: dt.datetime
) -> Link | None:
    """A link to the file, replacing the previous one. None when there is no file to give."""
    export = await _locked(session, clinic_id=user.clinic_id, export_id=export_id, now=now)
    if export is None or export.status is not ExportStatus.READY:
        return None
    token = secrets.token_urlsafe(32)
    export.link_token_hash = _digest(token)
    export.link_expires_at = now + LINK_LIFETIME
    await session.flush()
    await record_access(session, AccessAction.READ, _access(export))
    return Link(token=token, expires_at=export.link_expires_at)


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


@dataclass(frozen=True, slots=True)
class File:
    name: str
    content: bytes
    format: ExportFormat


async def take(
    session: AsyncSession,
    user: CurrentUser,
    export_id: uuid.UUID,
    token: str,
    *,
    now: dt.datetime,
) -> File | None:
    """The file, once: handing it over erases it. None for a link that is not good any more."""
    export = await _locked(session, clinic_id=user.clinic_id, export_id=export_id, now=now)
    if (
        export is None
        or export.status is not ExportStatus.READY
        or export.content is None
        or export.link_token_hash is None
        or export.link_expires_at is None
        or export.link_expires_at <= now
        or not hmac.compare_digest(export.link_token_hash, _digest(token))
    ):
        return None
    content = decrypt_bytes(export.content)
    export.content = export.link_token_hash = export.link_expires_at = export.expires_at = None
    export.downloaded_at = now
    export.status = ExportStatus.DOWNLOADED
    await session.flush()
    await record_access(session, AccessAction.EXPORT_DOWNLOAD, _access(export))
    name = f"pacientes_{export.starts_on}_{export.ends_on}.{export.format}"
    return File(name=name, content=content, format=export.format)


# ------------------------------------------------------------------- making the file


async def generate(clinic_id: uuid.UUID, export_id: uuid.UUID) -> None:
    """Make one approved file, in transactions of its own.

    Whoever gets here first makes it: the request that asked for it, right after answering, or
    the worker, for what a restart left behind. Nobody waits for the outcome, so a failure is
    written on the export, by the kind of error only: the text of a database error can quote a
    patient's row.
    """
    context = AuditContext(
        actor_kind=ActorKind.SYSTEM,
        actor_id="exports",
        clinic_id=clinic_id,
        purpose="controlled_export",
    )
    with audit_context(context):
        async with get_sessionmaker()() as session:
            await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
            export = await session.scalar(
                select(DataExport)
                .where(DataExport.id == export_id, DataExport.status == ExportStatus.APPROVED)
                .with_for_update(skip_locked=True)
            )
            if export is None:
                return
            try:
                await _make(session, export)
                await session.commit()
            except Exception as error:
                await session.rollback()
                await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
                await session.execute(
                    update(DataExport)
                    .where(DataExport.id == export_id, DataExport.status == ExportStatus.APPROVED)
                    .values(
                        status=ExportStatus.FAILED,
                        failure=type(error).__name__[:100],
                        expires_at=None,
                    )
                )
                await session.commit()
                log.error("exports.failed", export_id=str(export_id), error=type(error).__name__)


async def generate_waiting(*, now: dt.datetime) -> int:
    """Expire what ran out of time and make what is still waiting, clinic by clinic."""
    waiting: list[tuple[uuid.UUID, uuid.UUID]] = []
    async with get_sessionmaker()() as session:
        for clinic_id in list(await session.scalars(select(Clinic.id))):
            await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
            await expire(session, clinic_id=clinic_id, now=now)
            waiting.extend(
                (clinic_id, export_id)
                for export_id in await session.scalars(
                    select(DataExport.id).where(
                        DataExport.clinic_id == clinic_id,
                        DataExport.status == ExportStatus.APPROVED,
                    )
                )
            )
        await session.commit()
    for clinic_id, export_id in waiting:
        await generate(clinic_id, export_id)
    return len(waiting)


async def _make(session: AsyncSession, export: DataExport) -> None:
    now = dt.datetime.now(BOGOTA)
    rows, patient_ids = await _rows(session, export, today=now.date())
    export.row_count = len(rows)
    table = [HEADINGS, *rows]
    if export.format is ExportFormat.CSV:
        content = await asyncio.to_thread(to_csv, table)
    else:
        cover = await _cover(session, export, now=now)
        content = await asyncio.to_thread(to_xlsx, {"Exportación": cover, "Pacientes": table})
    export.sha256 = hashlib.sha256(content).hexdigest()

    # In the log before the file can be downloaded, and in transactions of their own: this
    # one keeps the row, so nobody else makes the same file meanwhile.
    detail = {"export": str(export.id), "requested_by": str(export.requested_by)}
    entries = [
        Access(
            resource="patients",
            resource_id=str(patient_id),
            patient_id=patient_id,
            fields_disclosed=FIELDS,
            detail=detail,
        )
        for patient_id in patient_ids
    ]
    for first in range(0, len(entries), _ENTRIES_AT_ONCE):
        async with get_sessionmaker()() as recording:
            await record_accesses(
                recording, AccessAction.DISCLOSE, entries[first : first + _ENTRIES_AT_ONCE]
            )
            await recording.commit()

    export.content = encrypt_bytes(content)
    export.generated_at = now
    export.expires_at = now + FILE_LIFETIME
    export.status = ExportStatus.READY
    await session.flush()
    await record_access(session, AccessAction.EXPORT_GENERATE, _access(export))


async def _rows(
    session: AsyncSession, export: DataExport, *, today: dt.date
) -> tuple[list[tuple[Cell, ...]], list[uuid.UUID]]:
    """A row for every patient with an appointment in the range, by name."""
    starts = func.lower(Appointment.during)
    first = dt.datetime.combine(export.starts_on, dt.time.min, BOGOTA)
    after = dt.datetime.combine(export.ends_on + dt.timedelta(days=1), dt.time.min, BOGOTA)
    in_range = (
        Appointment.clinic_id == export.clinic_id,
        Appointment.status != AppointmentStatus.HOLD,
        starts >= first,
        starts < after,
    )
    visits: dict[uuid.UUID, list[str]] = defaultdict(list)
    found = await session.execute(
        select(Appointment.patient_id, starts, Appointment.status).where(*in_range).order_by(starts)
    )
    for patient_id, start, status in found.tuples():
        visits[patient_id].append(f"{start.astimezone(BOGOTA):%Y-%m-%d %H:%M} {STATUS_ES[status]}")
    patients = await session.scalars(
        select(Patient).where(
            Patient.clinic_id == export.clinic_id,
            Patient.deleted_at.is_(None),
            Patient.id.in_(select(Appointment.patient_id).where(*in_range)),
        )
    )
    by_name = sorted(patients, key=lambda patient: (_name(patient).casefold(), str(patient.id)))
    rows: list[tuple[Cell, ...]] = [
        (
            _name(patient),
            patient.document_type.value,
            patient.document_number,
            patient.phone_e164,
            patient.email,
            _minor(patient.birth_date, today),
            "; ".join(visits[patient.id]),
        )
        for patient in by_name
    ]
    return rows, [patient.id for patient in by_name]


def _name(patient: Patient) -> str:
    return f"{patient.given_names} {patient.family_names}".strip()


def _minor(birth_date: dt.date | None, today: dt.date) -> str:
    if birth_date is None:
        return "Sin fecha de nacimiento"
    return "Sí" if age_on(birth_date, today) < 18 else "No"


async def _cover(
    session: AsyncSession, export: DataExport, *, now: dt.datetime
) -> list[tuple[Cell, ...]]:
    """The first sheet: what this file is, so a copy found later explains itself."""
    clinic = await session.get_one(Clinic, export.clinic_id)
    who = await accounts.names(session, clinic_id=export.clinic_id)
    return [
        ("Exportación de datos completos de pacientes", None),
        ("Clínica", clinic.name),
        ("Solicitada por", who.get(str(export.requested_by))),
        ("Solicitada el", f"{export.requested_at.astimezone(BOGOTA):%Y-%m-%d %H:%M}"),
        ("Aprobada por", who.get(str(export.decided_by), "No requiere segunda aprobación")),
        ("Motivo", REASON_ES[export.reason_code]),
        ("Justificación", export.justification),
        ("Referencia", export.ticket_reference),
        ("Citas desde", export.starts_on.isoformat()),
        ("Citas hasta", export.ends_on.isoformat()),
        ("Generada el", f"{now:%Y-%m-%d %H:%M}"),
        ("Pacientes", export.row_count),
        ("Exportación No.", str(export.id)),
    ]
