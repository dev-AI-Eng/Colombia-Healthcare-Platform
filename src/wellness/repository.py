"""Reads for wellness check-ins: the staff list.

A check-in names its patient, so every read that returns one records an audit
entry per row, like the surgical and appointment repositories. Soft-deleted
patients are excluded.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.registry.models import Patient
from src.wellness.models import WellnessCheckin, WellnessStatus


@dataclass(frozen=True, slots=True)
class CheckinView:
    checkin: WellnessCheckin
    patient_given_names: str
    patient_family_names: str


def _statement(clinic_id: uuid.UUID) -> Select[Any]:
    return (
        select(WellnessCheckin, Patient.given_names, Patient.family_names)
        .join(Patient, Patient.id == WellnessCheckin.patient_id)
        .where(WellnessCheckin.clinic_id == clinic_id, Patient.deleted_at.is_(None))
    )


def _to_view(row: Any) -> CheckinView:
    checkin, given, family = row
    return CheckinView(checkin=checkin, patient_given_names=given, patient_family_names=family)


async def get_checkin(
    session: AsyncSession, *, clinic_id: uuid.UUID, checkin_id: uuid.UUID
) -> CheckinView | None:
    row = (
        await session.execute(_statement(clinic_id).where(WellnessCheckin.id == checkin_id))
    ).first()
    if row is None:
        return None
    view = _to_view(row)
    await record_access(
        session,
        AccessAction.READ,
        Access(
            resource="wellness_checkins",
            resource_id=str(view.checkin.id),
            patient_id=view.checkin.patient_id,
        ),
    )
    return view


async def list_checkins(
    session: AsyncSession, *, clinic_id: uuid.UUID, status: WellnessStatus | None = None
) -> list[CheckinView]:
    statement = _statement(clinic_id).order_by(WellnessCheckin.scheduled_for.desc())
    if status is not None:
        statement = statement.where(WellnessCheckin.status == status)
    views = [_to_view(row) for row in (await session.execute(statement)).all()]
    if views:
        await record_accesses(
            session,
            AccessAction.READ,
            [
                Access(
                    resource="wellness_checkins",
                    resource_id=str(v.checkin.id),
                    patient_id=v.checkin.patient_id,
                )
                for v in views
            ],
        )
    return views
