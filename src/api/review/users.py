"""The accounts of the clinic, for its administrator.

An account is created with a link and not with a password: the person chooses their own and
adds their phone, so nobody else ever knows either. The link is returned once, here, for the
administrator to hand over; it is not e-mailed, because a mailbox is not where the key to
patient data should wait.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from src.accounts import service as accounts
from src.accounts.models import User, UserRole
from src.accounts.service import AccountError, Invitation
from src.api.dependencies import AdminDep, SessionDep, require_admin

router = APIRouter(prefix="/users", dependencies=[Depends(require_admin)])

#: Not a full validation of an address, which only sending to it can give. It catches the
#: typing mistakes that would make an account nobody can sign in to.
EMAIL_SHAPE = r"^[^\s@]+@[^\s@]+\.[^\s@]+$"


class UserIn(BaseModel):
    full_name: Annotated[str, Field(min_length=3, max_length=200, pattern=r"\S")]
    email: Annotated[str, Field(max_length=254, pattern=EMAIL_SHAPE)]
    role: UserRole


class RoleIn(BaseModel):
    role: UserRole


class DoctorIn(BaseModel):
    #: Null takes the link away.
    doctor_id: uuid.UUID | None


class UserOut(BaseModel):
    id: uuid.UUID
    full_name: str
    email: str
    role: str
    doctor_id: uuid.UUID | None
    status: Literal["active", "invited", "locked", "disabled"]
    created_at: datetime
    last_sign_in_at: datetime | None

    @classmethod
    def build(cls, user: User, *, now: datetime) -> UserOut:
        state: Literal["active", "invited", "locked", "disabled"] = "active"
        if user.disabled_at is not None:
            state = "disabled"
        elif user.password_hash is None:
            state = "invited"
        elif user.locked_until is not None and user.locked_until > now:
            state = "locked"
        return cls(
            id=user.id,
            full_name=user.full_name,
            email=user.email,
            role=user.role,
            doctor_id=user.doctor_id,
            status=state,
            created_at=user.created_at,
            last_sign_in_at=user.last_sign_in_at,
        )


class InvitationOut(BaseModel):
    user: UserOut
    #: The end of the link, `/activate#<token>`. Shown once: only its hash is kept.
    activation_token: str
    activation_expires_at: datetime

    @classmethod
    def build(cls, invitation: Invitation, *, now: datetime) -> InvitationOut:
        return cls(
            user=UserOut.build(invitation.user, now=now),
            activation_token=invitation.token,
            activation_expires_at=invitation.expires_at,
        )


async def _change[T](call: Awaitable[T]) -> T:
    """Run an account change, turning a refusal into the answer an administrator reads."""
    try:
        return await call
    except AccountError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, error.detail_es) from error
    except LookupError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "user not found") from error


@router.get("", response_model=list[UserOut], summary="Every account of the clinic")
async def list_users(session: SessionDep, admin: AdminDep) -> list[UserOut]:
    now = datetime.now(UTC)
    found = await accounts.list_users(session, clinic_id=admin.clinic_id)
    return [UserOut.build(user, now=now) for user in found]


@router.post(
    "",
    response_model=InvitationOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create an account and its activation link",
)
async def create_user(session: SessionDep, admin: AdminDep, body: UserIn) -> InvitationOut:
    now = datetime.now(UTC)
    invitation = await _change(
        accounts.invite(
            session,
            clinic_id=admin.clinic_id,
            full_name=body.full_name,
            email=body.email,
            role=body.role,
            created_by=admin.id,
            now=now,
        )
    )
    return InvitationOut.build(invitation, now=now)


@router.post(
    "/{user_id}/reset",
    response_model=InvitationOut,
    summary="New link for somebody who lost their phone or password",
)
async def reset_user(session: SessionDep, admin: AdminDep, user_id: uuid.UUID) -> InvitationOut:
    """Ends their sessions and removes the password and the second factor."""
    now = datetime.now(UTC)
    return InvitationOut.build(
        await _change(accounts.reset(session, admin, user_id, now=now)), now=now
    )


@router.post("/{user_id}/disable", response_model=UserOut, summary="Close an account")
async def disable_user(session: SessionDep, admin: AdminDep, user_id: uuid.UUID) -> UserOut:
    now = datetime.now(UTC)
    user = await _change(accounts.set_disabled(session, admin, user_id, disabled=True, now=now))
    return UserOut.build(user, now=now)


@router.post("/{user_id}/enable", response_model=UserOut, summary="Open a closed account again")
async def enable_user(session: SessionDep, admin: AdminDep, user_id: uuid.UUID) -> UserOut:
    now = datetime.now(UTC)
    user = await _change(accounts.set_disabled(session, admin, user_id, disabled=False, now=now))
    return UserOut.build(user, now=now)


@router.post("/{user_id}/role", response_model=UserOut, summary="Change what an account may do")
async def change_role(
    session: SessionDep, admin: AdminDep, user_id: uuid.UUID, body: RoleIn
) -> UserOut:
    """The person signs in again, with the new role."""
    now = datetime.now(UTC)
    user = await _change(accounts.set_role(session, admin, user_id, role=body.role, now=now))
    return UserOut.build(user, now=now)


@router.post(
    "/{user_id}/doctor", response_model=UserOut, summary="Say which doctor an account belongs to"
)
async def change_doctor(
    session: SessionDep, admin: AdminDep, user_id: uuid.UUID, body: DoctorIn
) -> UserOut:
    """What lets that person approve the surgeries they are assigned to, and nobody else."""
    user = await _change(accounts.set_doctor(session, admin, user_id, doctor_id=body.doctor_id))
    return UserOut.build(user, now=datetime.now(UTC))
