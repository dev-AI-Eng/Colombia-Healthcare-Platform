"""Wellness check-in API, mounted at /wellness.

Behind the same gate as the review and onboarding APIs: synthetic-data mode
only, loopback-only while that is on. It serves patient data (a check-in names
its patient), so the repository audits reads and the service audits writes.

Staff schedule check-ins and see the list here; a patient's *reply* is not shown
here but in the existing escalations queue, because the reply is raised as an
escalation (reason `wellness_reply`) so one staff screen covers every case.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select

from src.api.dependencies import ClinicScopeDep, SessionDep, require_found
from src.api.review.access import require_synthetic_review
from src.registry.models import Clinic
from src.wellness import repository, service
from src.wellness.models import WellnessStatus
from src.wellness.repository import CheckinView

router = APIRouter(
    prefix="/wellness",
    tags=["wellness (synthetic data only)"],
    dependencies=[Depends(require_synthetic_review)],
)


def _raise(error: service.WellnessError) -> None:
    code = (
        status.HTTP_404_NOT_FOUND
        if isinstance(error, service.NotFound)
        else status.HTTP_409_CONFLICT
    )
    raise HTTPException(status_code=code, detail=error.detail_es)


class CheckinOut(BaseModel):
    id: uuid.UUID
    patient_name: str
    status: WellnessStatus
    scheduled_for: datetime
    sent_at: datetime | None
    replied_at: datetime | None


class ScheduleCheckinIn(BaseModel):
    patient_id: uuid.UUID
    scheduled_for: datetime


def _to_out(view: CheckinView) -> CheckinOut:
    return CheckinOut(
        id=view.checkin.id,
        patient_name=f"{view.patient_given_names} {view.patient_family_names}".strip(),
        status=view.checkin.status,
        scheduled_for=view.checkin.scheduled_for,
        sent_at=view.checkin.sent_at,
        replied_at=view.checkin.replied_at,
    )


@router.get("/checkins", response_model=list[CheckinOut], summary="Wellness check-ins")
async def list_checkins(
    db: SessionDep, scope: ClinicScopeDep, status_filter: WellnessStatus | None = None
) -> list[CheckinOut]:
    views = await repository.list_checkins(db, clinic_id=scope.clinic_id, status=status_filter)
    return [_to_out(v) for v in views]


@router.post(
    "/checkins",
    response_model=CheckinOut,
    status_code=status.HTTP_201_CREATED,
    summary="Schedule a wellness check-in",
)
async def schedule_checkin(
    db: SessionDep, scope: ClinicScopeDep, body: ScheduleCheckinIn
) -> CheckinOut:
    config = await db.scalar(select(Clinic.settings).where(Clinic.id == scope.clinic_id))
    try:
        checkin = await service.schedule_checkin(
            db,
            clinic_id=scope.clinic_id,
            patient_id=body.patient_id,
            scheduled_for=body.scheduled_for,
            min_interval=service.min_interval_days(config),
        )
    except service.WellnessError as error:
        _raise(error)
    view = require_found(
        await repository.get_checkin(db, clinic_id=scope.clinic_id, checkin_id=checkin.id),
        "Check-in",
    )
    return _to_out(view)


@router.post(
    "/checkins/{checkin_id}/cancel",
    response_model=CheckinOut,
    summary="Cancel a check-in not yet sent",
)
async def cancel_checkin(
    db: SessionDep, scope: ClinicScopeDep, checkin_id: uuid.UUID
) -> CheckinOut:
    try:
        await service.cancel_checkin(db, clinic_id=scope.clinic_id, checkin_id=checkin_id)
    except service.WellnessError as error:
        _raise(error)
    view = require_found(
        await repository.get_checkin(db, clinic_id=scope.clinic_id, checkin_id=checkin_id),
        "Check-in",
    )
    return _to_out(view)


__all__ = ["router"]
