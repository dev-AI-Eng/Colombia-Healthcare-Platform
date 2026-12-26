"""The clinic protocol knowledge base, over HTTP (M10 store, M11 screen).

Administrator-only. A protocol is the clinic's own policy wording, drawn on by
the conversation agent as a verified source; it is not patient data, but it is
behind row-level security and a change is audited like any other configuration
change, so the clinic has a record of who reworded it.

The content is gated here with the same `check_clinic_text` the conversation
uses, so a protocol carrying medical advice or a clinical-preparation
instruction is refused at save time (rule 5) rather than stored and silently
dropped every time it would be sent.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, StringConstraints

from src.api.dependencies import AdminDep, SessionDep, require_admin
from src.audit.context import AccessAction
from src.audit.service import Access, record_access
from src.conversation.validator import check_clinic_text
from src.knowledge import repository as knowledge
from src.knowledge.models import MAX_PROTOCOL_CHARS, ProtocolTopic

router = APIRouter(prefix="/protocols", dependencies=[Depends(require_admin)])

#: Shown when the content would give medical advice or a preparation instruction.
#: Spanish only, no rule labels: the labels are English and this reaches a screen.
PROTOCOL_REFUSED: Final = (
    "Ese texto daría consejo médico o una instrucción de preparación clínica, "
    "así que no puede guardarse. Deje una nota administrativa, sin indicaciones clínicas."
)


class ProtocolIn(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    content: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_PROTOCOL_CHARS)
    ]
    #: Off keeps the wording but stops the agent drawing on it.
    active: bool = True


class ProtocolOut(BaseModel):
    topic: ProtocolTopic
    title: str
    content: str
    active: bool
    created_at: datetime


@router.get("", response_model=list[ProtocolOut], summary="The clinic's protocols")
async def read_protocols(session: SessionDep, admin: AdminDep) -> list[ProtocolOut]:
    rows = await knowledge.list_protocols(session, clinic_id=admin.clinic_id)
    return [
        ProtocolOut(
            topic=row.topic,
            title=row.title,
            content=row.content,
            active=row.active,
            created_at=row.created_at,
        )
        for row in rows
    ]


@router.put("/{topic}", response_model=ProtocolOut, summary="Set the clinic's protocol for a topic")
async def set_protocol(
    session: SessionDep, admin: AdminDep, topic: ProtocolTopic, body: ProtocolIn
) -> ProtocolOut:
    """Upsert the protocol for a topic. Unknown topics are refused by the enum."""
    if check_clinic_text(body.content):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, PROTOCOL_REFUSED)
    protocol = await knowledge.set_protocol(
        session,
        clinic_id=admin.clinic_id,
        topic=topic,
        title=body.title,
        content=body.content,
        active=body.active,
    )
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(
            resource="clinic_protocols",
            resource_id=str(protocol.id),
            detail={"topic": topic.value, "active": body.active},
        ),
    )
    return ProtocolOut(
        topic=protocol.topic,
        title=protocol.title,
        content=protocol.content,
        active=protocol.active,
        created_at=protocol.created_at,
    )
