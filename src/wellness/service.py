"""Scheduling, cancelling and the state transitions of a wellness check-in.

The frequency cap here is not cosmetic: a business-initiated wellness message
risks Meta's *marketing* classification, which is capped per user and billed at
many times a utility message (architecture risk 8). So a patient is not
scheduled a check-in within `min_interval_days` of one they already have.

Sending is `src.wellness.dispatch`; a reply is `src.wellness.inbound`. This
module owns the row's life and the one rule that guards cost.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access
from src.wellness.models import WellnessCheckin, WellnessStatus

#: Default smallest gap between two check-ins for one patient. A clinic may set
#: its own in `clinics.settings` under this key; anything invalid falls back here.
MIN_INTERVAL_DAYS = 7
MIN_INTERVAL_SETTING = "wellness_min_interval_days"


class WellnessError(Exception):
    """A wellness write refused on a rule. Carries Spanish for staff."""

    def __init__(self, detail_es: str) -> None:
        super().__init__(detail_es)
        self.detail_es = detail_es


class TooSoon(WellnessError):
    """A check-in would fall within the frequency cap of an existing one."""

    def __init__(self, days: int) -> None:
        super().__init__(
            f"Ya hay un chequeo de bienestar para este paciente dentro de {days} días. "
            "Espere a que pase ese plazo o cancele el existente."
        )


class NotFound(WellnessError):
    def __init__(self) -> None:
        super().__init__("No existe ese chequeo de bienestar.")


def min_interval_days(config: dict[str, object] | None) -> int:
    value = (config or {}).get(MIN_INTERVAL_SETTING)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return MIN_INTERVAL_DAYS


async def schedule_checkin(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    patient_id: uuid.UUID,
    scheduled_for: datetime,
    min_interval: int = MIN_INTERVAL_DAYS,
) -> WellnessCheckin:
    """Put a wellness check-in on the calendar, unless the cap forbids it.

    The cap looks at non-cancelled check-ins for this patient whose time is
    within `min_interval` days either side of the new one.
    """
    gap = timedelta(days=min_interval)
    clash = await session.scalar(
        select(WellnessCheckin.id).where(
            WellnessCheckin.clinic_id == clinic_id,
            WellnessCheckin.patient_id == patient_id,
            WellnessCheckin.status != WellnessStatus.CANCELLED,
            WellnessCheckin.scheduled_for > scheduled_for - gap,
            WellnessCheckin.scheduled_for < scheduled_for + gap,
        )
    )
    if clash is not None:
        raise TooSoon(min_interval)

    checkin = WellnessCheckin(
        clinic_id=clinic_id,
        patient_id=patient_id,
        scheduled_for=scheduled_for,
        status=WellnessStatus.SCHEDULED,
    )
    session.add(checkin)
    await session.flush()
    await record_access(
        session,
        AccessAction.CREATE,
        Access(resource="wellness_checkins", resource_id=str(checkin.id), patient_id=patient_id),
    )
    await session.flush()
    return checkin


async def cancel_checkin(
    session: AsyncSession, *, clinic_id: uuid.UUID, checkin_id: uuid.UUID
) -> WellnessCheckin:
    """Withdraw a check-in. Only one not yet sent can be cancelled."""
    checkin = await session.scalar(
        select(WellnessCheckin).where(
            WellnessCheckin.id == checkin_id, WellnessCheckin.clinic_id == clinic_id
        )
    )
    if checkin is None:
        raise NotFound()
    if checkin.status != WellnessStatus.SCHEDULED:
        raise WellnessError("Solo un chequeo aún no enviado puede cancelarse.")
    checkin.status = WellnessStatus.CANCELLED
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(
            resource="wellness_checkins",
            resource_id=str(checkin.id),
            patient_id=checkin.patient_id,
        ),
    )
    await session.flush()
    return checkin
