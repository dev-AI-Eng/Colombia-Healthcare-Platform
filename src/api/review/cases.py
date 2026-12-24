"""Pending cases: what the automated flow handed to a person, and how the person closes it."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel, StringConstraints

from src.api.dependencies import ClinicScopeDep, PageDep, SessionDep, UserDep, require_found
from src.api.review.live import TOPIC_ESCALATIONS, notify
from src.api.review.schemas import EscalationOut, Page, to_page
from src.core.timezones import BOGOTA
from src.scheduling import repository
from src.scheduling.models import EscalationStatus

router = APIRouter()


@router.get(
    "/escalations",
    response_model=Page[EscalationOut],
    summary="The queue of things a human has to deal with",
)
async def list_escalations(
    session: SessionDep,
    scope: ClinicScopeDep,
    page: PageDep,
    status_filter: Annotated[
        EscalationStatus | None,
        Query(alias="status", description="Only open ones, or only resolved ones."),
    ] = None,
    patient_id: uuid.UUID | None = None,
) -> Page[EscalationOut]:
    """Open cases first, the soonest appointment before the rest.

    This is what makes M2's fallback criterion visible: when no slot satisfies a
    patient, the request lands here rather than in a silent dead end. The
    attendance sweep writes here too.
    """
    result = await repository.list_escalations(
        session, clinic_id=scope.clinic_id, page=page, status=status_filter, patient_id=patient_id
    )
    return to_page(result, [EscalationOut.build(view) for view in result.items])


class ResolutionIn(BaseModel):
    #: What was done about it, for whoever reads the case later.
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


@router.post(
    "/escalations/{escalation_id}/resolve",
    response_model=EscalationOut,
    summary="Mark one escalation dealt with",
)
async def resolve_escalation(
    session: SessionDep,
    user: UserDep,
    scope: ClinicScopeDep,
    escalation_id: uuid.UUID,
    body: ResolutionIn,
) -> EscalationOut:
    """Close it, recording who, when and what they did.

    The row is never deleted, so nothing leaves the queue without a record.
    Resolving one that is already resolved answers 404 rather than moving the
    timestamp: the first person dealt with it, and that is the time that matters.
    """
    view = require_found(
        await repository.resolve_escalation(
            session,
            clinic_id=scope.clinic_id,
            escalation_id=escalation_id,
            resolved_by=user.id,
            note=body.note,
            now=dt.datetime.now(BOGOTA),
        ),
        "open escalation",
    )
    notify(scope.clinic_id, TOPIC_ESCALATIONS)
    return EscalationOut.build(view)
