"""Reading and writing clinic protocols.

Every function takes `clinic_id` as a required keyword and filters on it, as the
tenancy convention requires: the row-level-security policy is what makes it
safe, the filter is what keeps it efficient.

Nothing here is a patient-data access: a protocol is the clinic's own policy
wording, which it shows every patient, so it is not audited the way a patient
record is (rule 8 covers patient data). The disclosure of a message that *draws
on* a protocol is audited where every outbound disclosure is, in the graph.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.knowledge.models import ClinicProtocol, ProtocolTopic


async def list_protocols(session: AsyncSession, *, clinic_id: uuid.UUID) -> list[ClinicProtocol]:
    """Every protocol the clinic has, active or not, newest topic first.

    For the administrator's screen, which shows the retired ones too so turning
    one off is visibly not a delete. The conversation uses `protocol_for`, which
    returns only the active one.
    """
    return list(
        await session.scalars(
            select(ClinicProtocol)
            .where(ClinicProtocol.clinic_id == clinic_id)
            .order_by(ClinicProtocol.topic, ClinicProtocol.created_at)
        )
    )


async def protocol_for(
    session: AsyncSession, *, clinic_id: uuid.UUID, topic: ProtocolTopic
) -> ClinicProtocol | None:
    """The clinic's active protocol for a topic, or `None`.

    One row per `(clinic, topic)` by the unique constraint, so this is a lookup,
    not a search: there is nothing to rank and exactly one entry to trace a
    message back to.
    """
    return (
        await session.execute(
            select(ClinicProtocol).where(
                ClinicProtocol.clinic_id == clinic_id,
                ClinicProtocol.topic == topic,
                ClinicProtocol.active.is_(True),
            )
        )
    ).scalar_one_or_none()


async def set_protocol(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    topic: ProtocolTopic,
    title: str,
    content: str,
    active: bool = True,
) -> ClinicProtocol:
    """Create or replace the clinic's protocol for a topic.

    Upsert on `(clinic, topic)` so re-running it updates the wording rather than
    violating the unique constraint. `active` defaults to on, which is what the
    operator command and the synthetic seeder want; the admin dashboard (M11)
    passes it so a clinic can retire a protocol without deleting it.
    """
    existing = (
        await session.execute(
            select(ClinicProtocol).where(
                ClinicProtocol.clinic_id == clinic_id, ClinicProtocol.topic == topic
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        existing.title = title
        existing.content = content
        existing.active = active
        return existing
    protocol = ClinicProtocol(
        clinic_id=clinic_id, topic=topic, title=title, content=content, active=active
    )
    session.add(protocol)
    await session.flush()
    return protocol
