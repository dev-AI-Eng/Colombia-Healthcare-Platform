"""Claim a provider message exactly once."""

from __future__ import annotations

import uuid

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.channels.models import InboundMessage
from src.channels.whatsapp import Inbound


async def claim(session: AsyncSession, *, clinic_id: uuid.UUID, inbound: Inbound) -> bool:
    """True if this is the first time the message was seen, False for a redelivery.

    One `INSERT ... ON CONFLICT DO NOTHING`, so two deliveries racing each other cannot
    both win: the database decides. The caller handles the message only on True, in the
    same transaction, so a failure that rolls the handling back also releases the claim
    and the provider's retry is processed rather than dropped.
    """
    stmt = (
        insert(InboundMessage)
        .values(
            clinic_id=clinic_id,
            provider_message_id=inbound.message_id,
            kind=inbound.kind.value,
            received_at=inbound.sent_at,
        )
        .on_conflict_do_nothing(constraint="uq_inbound_messages_clinic_id_provider_message_id")
        .returning(InboundMessage.id)
    )
    return (await session.execute(stmt)).scalar_one_or_none() is not None
