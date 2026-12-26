"""Reads for telemedicine sessions: the staff list and one session's detail.

A session is patient data (it names the patient whose consultation it is), so
every read records an audit entry, exactly like the documents and appointments
reads. The tokens are returned here because the join links are built from them
for staff to send; the row store is behind row-level security.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.registry.models import Patient
from src.registry.repository import not_deleted
from src.telemedicine.models import TelemedicineSession


@dataclass(frozen=True, slots=True)
class SessionView:
    session: TelemedicineSession
    patient_name: str | None


def _statement(clinic_id: uuid.UUID) -> Select[Any]:
    patient = aliased(Patient)
    return (
        select(TelemedicineSession, patient.given_names, patient.family_names)
        .outerjoin(patient, patient.id == TelemedicineSession.patient_id)
        .where(
            TelemedicineSession.clinic_id == clinic_id,
            not_deleted(TelemedicineSession.patient_id),
        )
    )


def _to_view(row: Any) -> SessionView:
    session, given, family = row
    name = f"{given} {family}".strip() if given is not None else None
    return SessionView(session=session, patient_name=name)


async def list_sessions(session: AsyncSession, *, clinic_id: uuid.UUID) -> list[SessionView]:
    statement = _statement(clinic_id).order_by(TelemedicineSession.created_at.desc())
    views = [_to_view(row) for row in (await session.execute(statement)).all()]
    if views:
        await record_accesses(
            session,
            AccessAction.READ,
            [
                Access(
                    resource="telemedicine_sessions",
                    resource_id=str(v.session.id),
                    patient_id=v.session.patient_id,
                )
                for v in views
            ],
        )
    return views


async def get_session(
    session: AsyncSession, *, clinic_id: uuid.UUID, session_id: uuid.UUID
) -> SessionView | None:
    row = (
        await session.execute(_statement(clinic_id).where(TelemedicineSession.id == session_id))
    ).first()
    if row is None:
        return None
    view = _to_view(row)
    await record_access(
        session,
        AccessAction.READ,
        Access(
            resource="telemedicine_sessions",
            resource_id=str(view.session.id),
            patient_id=view.session.patient_id,
        ),
    )
    return view
