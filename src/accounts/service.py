"""Signing in, sessions, and managing the accounts of a clinic.

The rules are those of ARCHITECTURE §11.5: a password and a second factor for everyone,
because every role here can read patient data; sessions that end on their own; and one
answer for every failure.

Failures are counted and recorded in the caller's transaction, and the functions *return* a
failure instead of raising it: an exception would roll the count back with everything else,
and the lock would never close. A caller that answers with an error has to commit first.

Rows of `users` are locked before anything is written to the audit log, everywhere, so two
requests cannot each hold what the other is waiting for.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Final

from sqlalchemy import ColumnElement, Select, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts import passwords, totp
from src.accounts.models import User, UserRole, UserSession
from src.audit.context import (
    DENIED,
    AccessAction,
    ActorKind,
    AuditContext,
    get_context,
    set_context,
)
from src.audit.service import Access, record_access
from src.core.crypto import blind_index
from src.core.logging import get_logger
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.registry.models import Clinic, Doctor

_log = get_logger(__name__)

#: A session nobody uses. An open dashboard refreshes itself and so never looks idle from
#: here; the page signs out on its own after half an hour without a key or a click.
IDLE: Final = timedelta(minutes=60)
#: A session however busy it is: one working day.
LIFETIME: Final = timedelta(hours=12)
#: Between the password and the code.
CODE_WINDOW: Final = timedelta(minutes=10)
ACTIVATION_LIFETIME: Final = timedelta(hours=72)
#: Wrong passwords and wrong codes count together. The count goes back to zero only on a
#: complete sign-in, so knowing the password does not buy unlimited guesses at the code.
MAX_FAILURES: Final = 5
LOCK: Final = timedelta(minutes=15)
#: `last_seen_at` moves at most this often, so a page making five calls writes once.
_SEEN_EVERY: Final = timedelta(minutes=1)

SIGN_IN_PURPOSE: Final = "sign_in"
STAFF_CHANNEL: Final = "staff_web"


@dataclass(frozen=True, slots=True)
class CurrentUser:
    """Whoever a complete session belongs to."""

    id: uuid.UUID
    clinic_id: uuid.UUID
    full_name: str
    role: UserRole
    session_id: uuid.UUID
    expires_at: datetime
    #: The doctor this account belongs to, if any.
    doctor_id: uuid.UUID | None = None

    @property
    def is_admin(self) -> bool:
        return self.role is UserRole.CLINIC_ADMIN


@dataclass(frozen=True, slots=True)
class Invitation:
    """A new or reset account, with the token of its link. The only time the token exists."""

    user: User
    token: str
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class Enrolment:
    """What the activation page shows."""

    full_name: str
    email: str
    clinic_name: str
    totp_secret: str
    totp_qr: str


class AccountError(Exception):
    """A change to an account that cannot be made. `detail_es` is for the administrator."""

    def __init__(self, detail_es: str) -> None:
        super().__init__(detail_es)
        self.detail_es = detail_es


def _digest(token: str) -> bytes:
    # A plain hash is enough: the token is 256 random bits, not something a person chose.
    return hashlib.sha256(token.encode("utf-8")).digest()


async def _enter_clinic(session: AsyncSession, found: ColumnElement[uuid.UUID]) -> bool:
    """Bind the clinic one of the lookup functions of migration 0019 names, if any."""
    clinic_id = await session.scalar(select(found))
    if clinic_id is None:
        return False
    await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
    return True


def _act_as(user: User, purpose: str) -> None:
    """Attribute what follows to this account. The request middleware discards it after."""
    current = get_context()
    set_context(
        AuditContext(
            actor_kind=ActorKind.STAFF,
            actor_id=str(user.id),
            clinic_id=user.clinic_id,
            purpose=purpose,
            channel=STAFF_CHANNEL,
            request_id=current.request_id,
            ip=current.ip,
        )
    )


def _on_account(user: User, event: str, **detail: str | int | bool | None) -> Access:
    return Access(resource="users", resource_id=str(user.id), detail={"event": event, **detail})


def _for_update[T: tuple[Any, ...]](statement: Select[T]) -> Select[T]:
    """Lock the rows, and read them as they are once locked.

    The session usually holds a copy already, from `authenticate`, and would hand that back:
    the count of failures and the last code used from before the lock, which is what the lock
    is for.

    `key_share`: strong enough to keep out another change to the account, and no more. A full
    `FOR UPDATE` also stops every row that names this person as its author from being written.
    One of those writes holds the audit log, which this transaction needs next: a deadlock.
    """
    return statement.with_for_update(key_share=True).execution_options(populate_existing=True)


def _is_locked(user: User, now: datetime) -> bool:
    return user.locked_until is not None and user.locked_until > now


async def _count_failure(session: AsyncSession, user: User, *, factor: str, now: datetime) -> None:
    user.failed_attempts += 1
    locks = user.failed_attempts >= MAX_FAILURES
    if locks:
        user.failed_attempts = 0
        user.locked_until = now + LOCK
    await record_access(
        session,
        AccessAction.SIGN_IN,
        Access(
            resource="users",
            resource_id=str(user.id),
            outcome=DENIED,
            detail={"factor": factor, "locked": locks},
        ),
    )


# ------------------------------------------------------------------- signing in


async def sign_in(session: AsyncSession, *, email: str, password: str, now: datetime) -> str | None:
    """Check a password. Returns the token of a session that waits for its code, or None.

    None says nothing about why. A disabled account, one never activated and one that does
    not exist cost the same time and get the same answer. While an account is locked the
    attempt is not recorded either: the lock is, and a script hammering one address must not
    be able to fill the audit log.
    """
    index = blind_index(email)
    user = None
    if await _enter_clinic(session, func.app.clinic_of_user_email(index)):
        user = await session.scalar(_for_update(select(User).where(User.email_bidx == index)))
    correct = await passwords.verify_password(password, user.password_hash if user else None)
    if user is None:
        _log.info("accounts.sign_in_unknown")
        return None
    _act_as(user, SIGN_IN_PURPOSE)
    if _is_locked(user, now):
        _log.info("accounts.sign_in_locked", user_id=str(user.id))
        return None
    if not correct or user.disabled_at is not None:
        await _count_failure(session, user, factor="password", now=now)
        return None

    token = secrets.token_urlsafe(32)
    session.add(
        UserSession(
            clinic_id=user.clinic_id,
            user_id=user.id,
            token_hash=_digest(token),
            last_seen_at=now,
            expires_at=now + CODE_WINDOW,
        )
    )
    await session.flush()
    return token


async def confirm_second_factor(
    session: AsyncSession, *, token: str, code: str, now: datetime
) -> tuple[str, CurrentUser] | None:
    """Complete a sign-in with the code of the authenticator app.

    The session gets a new token: whoever learned the first one, before the code, holds
    nothing afterwards.
    """
    digest = _digest(token)
    if not await _enter_clinic(session, func.app.clinic_of_session(digest)):
        return None
    pending = await session.scalar(
        select(UserSession).where(
            UserSession.token_hash == digest,
            UserSession.second_factor_at.is_(None),
            UserSession.revoked_at.is_(None),
            UserSession.expires_at > now,
        )
    )
    if pending is None:
        return None
    user = await session.scalar(
        _for_update(select(User).where(User.id == pending.user_id, User.disabled_at.is_(None)))
    )
    if user is None or user.totp_secret is None:
        return None
    _act_as(user, SIGN_IN_PURPOSE)
    if _is_locked(user, now):
        return None
    step = totp.matching_step(user.totp_secret, code, at=now, last_step=user.totp_last_step)
    if step is None:
        await _count_failure(session, user, factor="code", now=now)
        return None

    user.totp_last_step = step
    user.failed_attempts = 0
    user.locked_until = None
    user.last_sign_in_at = now
    fresh = secrets.token_urlsafe(32)
    pending.token_hash = _digest(fresh)
    pending.second_factor_at = now
    pending.last_seen_at = now
    pending.expires_at = now + LIFETIME
    await record_access(
        session, AccessAction.SIGN_IN, Access(resource="users", resource_id=str(user.id))
    )
    return fresh, _current(user, pending)


def _current(user: User, row: UserSession) -> CurrentUser:
    return CurrentUser(
        id=user.id,
        clinic_id=user.clinic_id,
        full_name=user.full_name,
        role=user.role,
        session_id=row.id,
        expires_at=row.expires_at,
        doctor_id=user.doctor_id,
    )


async def authenticate(session: AsyncSession, *, token: str, now: datetime) -> CurrentUser | None:
    """The user behind a session cookie, with their clinic bound to the transaction."""
    digest = _digest(token)
    if not await _enter_clinic(session, func.app.clinic_of_session(digest)):
        return None
    found = (
        await session.execute(
            select(UserSession, User)
            .join(User, User.id == UserSession.user_id)
            .where(
                UserSession.token_hash == digest,
                UserSession.second_factor_at.is_not(None),
                UserSession.revoked_at.is_(None),
                UserSession.expires_at > now,
                UserSession.last_seen_at > now - IDLE,
                User.disabled_at.is_(None),
            )
        )
    ).one_or_none()
    if found is None:
        return None
    row, user = found
    if row.last_seen_at < now - _SEEN_EVERY:
        # SKIP LOCKED: a page's parallel calls all want to move this, and the ones that find
        # another already doing it have nothing to wait for.
        stale = (
            select(UserSession.id)
            .where(UserSession.id == row.id, UserSession.last_seen_at < now - _SEEN_EVERY)
            .with_for_update(skip_locked=True)
        )
        await session.execute(
            update(UserSession)
            .where(UserSession.id.in_(stale))
            .values(last_seen_at=now)
            .execution_options(synchronize_session=False)
        )
    return _current(user, row)


async def sign_out(session: AsyncSession, user: CurrentUser, *, now: datetime) -> None:
    await session.execute(
        update(UserSession).where(UserSession.id == user.session_id).values(revoked_at=now)
    )
    await record_access(
        session, AccessAction.SIGN_OUT, Access(resource="users", resource_id=str(user.id))
    )


async def verify_step_up(
    session: AsyncSession, user: CurrentUser, *, password: str, code: str, now: datetime
) -> bool:
    """Ask a signed-in person to prove again who they are, for one request.

    The answer belongs to the request that carries the password and the code. No "recently
    verified" state is kept, so there is nothing to reuse. Failures count towards the same
    lock as a sign-in: an open session must not be a place to guess a password.
    """
    account = await session.scalar(_for_update(select(User).where(User.id == user.id)))
    if account is None or account.totp_secret is None or _is_locked(account, now):
        return False
    correct = await passwords.verify_password(password, account.password_hash)
    step = totp.matching_step(account.totp_secret, code, at=now, last_step=account.totp_last_step)
    if not correct or step is None:
        await _count_failure(session, account, factor="code" if correct else "password", now=now)
        return False
    account.totp_last_step = step
    account.failed_attempts = 0
    return True


# ------------------------------------------------------------- the activation link


def _new_link(user: User, now: datetime) -> Invitation:
    token = secrets.token_urlsafe(32)
    user.activation_token_hash = _digest(token)
    user.activation_expires_at = now + ACTIVATION_LIFETIME
    return Invitation(user=user, token=token, expires_at=user.activation_expires_at)


async def _user_of_link(session: AsyncSession, token: str, now: datetime) -> User | None:
    digest = _digest(token)
    if not await _enter_clinic(session, func.app.clinic_of_activation(digest)):
        return None
    user: User | None = await session.scalar(
        _for_update(
            select(User).where(
                User.activation_token_hash == digest,
                User.activation_expires_at > now,
                User.disabled_at.is_(None),
            )
        )
    )
    return user


async def begin_activation(session: AsyncSession, *, token: str, now: datetime) -> Enrolment | None:
    """What the person needs to finish their account, or None for a link that is no good.

    The secret is created on the first visit and kept on the next ones, so reloading the page
    does not leave the phone with a code that no longer works.
    """
    user = await _user_of_link(session, token, now)
    if user is None:
        return None
    if user.totp_secret is None:
        user.totp_secret = totp.new_secret()
        await session.flush()
    clinic = await session.get_one(Clinic, user.clinic_id)
    return Enrolment(
        full_name=user.full_name,
        email=user.email,
        clinic_name=clinic.name,
        totp_secret=user.totp_secret,
        totp_qr=totp.qr_data_uri(user.totp_secret, account=user.email),
    )


async def complete_activation(
    session: AsyncSession, *, token: str, password: str, code: str, now: datetime
) -> bool:
    """Set the password and the second factor, and spend the link.

    False for a link that is no good. `AccountError` for a password or a code that has to be
    corrected: the link is still good, so the person tries again.
    """
    user = await _user_of_link(session, token, now)
    if user is None or user.totp_secret is None:
        return False
    problem = passwords.problem_with(password, email=user.email)
    if problem is not None:
        raise AccountError(problem)
    step = totp.matching_step(user.totp_secret, code, at=now, last_step=None)
    if step is None:
        raise AccountError("El código no es correcto. Escriba el que muestra la aplicación ahora.")
    user.password_hash = await passwords.hash_password(password)
    user.totp_confirmed_at = now
    user.totp_last_step = step
    user.failed_attempts = 0
    user.locked_until = None
    user.activation_token_hash = None
    user.activation_expires_at = None
    _act_as(user, "account_activation")
    await record_access(session, AccessAction.UPDATE, _on_account(user, "activated"))
    return True


# ------------------------------------------------------------- managing accounts


async def list_users(session: AsyncSession, *, clinic_id: uuid.UUID) -> list[User]:
    return list(
        await session.scalars(
            select(User)
            .where(User.clinic_id == clinic_id)
            .order_by(User.disabled_at.is_not(None), User.full_name, User.id)
        )
    )


async def names(session: AsyncSession, *, clinic_id: uuid.UUID) -> dict[str, str]:
    """Who each account id is, for the screens that say who did something."""
    rows = await session.execute(select(User.id, User.full_name).where(User.clinic_id == clinic_id))
    return {str(user_id): full_name for user_id, full_name in rows}


async def invite(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    full_name: str,
    email: str,
    role: UserRole,
    created_by: uuid.UUID | None,
    now: datetime,
) -> Invitation:
    user = User(
        clinic_id=clinic_id,
        email=email.strip(),
        email_bidx=blind_index(email),
        full_name=full_name.strip(),
        role=role,
        created_by=created_by,
    )
    invitation = _new_link(user, now)
    try:
        async with session.begin_nested():
            session.add(user)
            await session.flush()
    except IntegrityError as error:
        # The index decides, not a query before it: two administrators can invite the same
        # person at once, and the row that is in the way may be in a clinic this one cannot see.
        raise AccountError("Ese correo ya tiene una cuenta.") from error
    await record_access(session, AccessAction.CREATE, _on_account(user, "invited", role=role.value))
    return invitation


async def _managed(session: AsyncSession, actor: CurrentUser, user_id: uuid.UUID) -> User:
    """The account an administrator is about to change, locked with their own.

    Nobody changes their own account here, and the actor is checked again under the lock. An
    active administrator therefore always remains: the one doing the changing. Without the
    lock, two of them could demote each other at the same moment and leave none.
    """
    if user_id == actor.id:
        raise AccountError("No puede cambiar su propia cuenta. Pídaselo a otro administrador.")
    found = {
        user.id: user
        for user in await session.scalars(
            _for_update(
                select(User)
                .where(User.clinic_id == actor.clinic_id, User.id.in_((actor.id, user_id)))
                .order_by(User.id)
            )
        )
    }
    me, other = found.get(actor.id), found.get(user_id)
    if me is None or me.disabled_at is not None or me.role is not UserRole.CLINIC_ADMIN:
        raise AccountError("Su cuenta ya no es de administración.")
    if other is None:
        raise LookupError(user_id)
    return other


async def revoke_sessions(
    session: AsyncSession, user: User, *, now: datetime, keep: uuid.UUID | None = None
) -> None:
    statement = update(UserSession).where(
        UserSession.user_id == user.id, UserSession.revoked_at.is_(None)
    )
    if keep is not None:
        statement = statement.where(UserSession.id != keep)
    await session.execute(statement.values(revoked_at=now))


async def restart_account(session: AsyncSession, user: User, *, now: datetime) -> Invitation:
    """Take away the password, the second factor and every session, and issue a new link."""
    user.password_hash = None
    user.totp_secret = None
    user.totp_confirmed_at = None
    user.totp_last_step = None
    user.failed_attempts = 0
    user.locked_until = None
    await revoke_sessions(session, user, now=now)
    return _new_link(user, now)


async def reset(
    session: AsyncSession, actor: CurrentUser, user_id: uuid.UUID, *, now: datetime
) -> Invitation:
    """For somebody who lost their phone or their password."""
    user = await _managed(session, actor, user_id)
    if user.disabled_at is not None:
        raise AccountError("La cuenta está desactivada. Actívela primero.")
    invitation = await restart_account(session, user, now=now)
    await record_access(session, AccessAction.UPDATE, _on_account(user, "reset"))
    return invitation


async def set_disabled(
    session: AsyncSession, actor: CurrentUser, user_id: uuid.UUID, *, disabled: bool, now: datetime
) -> User:
    user = await _managed(session, actor, user_id)
    user.disabled_at = now if disabled else None
    if disabled:
        # Reopening the account must not give back a doctor's signature unnoticed.
        user.doctor_id = None
        await revoke_sessions(session, user, now=now)
    await record_access(
        session, AccessAction.UPDATE, _on_account(user, "disabled" if disabled else "enabled")
    )
    return user


async def set_role(
    session: AsyncSession, actor: CurrentUser, user_id: uuid.UUID, *, role: UserRole, now: datetime
) -> User:
    user = await _managed(session, actor, user_id)
    user.role = role
    await revoke_sessions(session, user, now=now)
    await record_access(session, AccessAction.UPDATE, _on_account(user, "role", role=role.value))
    return user


async def set_doctor(
    session: AsyncSession, actor: CurrentUser, user_id: uuid.UUID, *, doctor_id: uuid.UUID | None
) -> User:
    """Say which doctor an account belongs to, or that it is nobody's.

    Never one's own (`_managed`): an administrator would become the doctor who approves.
    """
    user = await _managed(session, actor, user_id)
    if user.disabled_at is not None:
        raise AccountError("La cuenta está desactivada. Actívela primero.")
    if doctor_id is not None:
        known = await session.scalar(
            select(Doctor.id).where(
                Doctor.id == doctor_id,
                Doctor.clinic_id == actor.clinic_id,
                Doctor.active.is_(True),
            )
        )
        if known is None:
            raise AccountError("No existe ese médico activo en esta clínica.")
    before = user.doctor_id
    try:
        async with session.begin_nested():
            user.doctor_id = doctor_id
            await session.flush()
    except IntegrityError as error:
        raise AccountError("Ese médico ya tiene otra cuenta. Quítesela primero.") from error
    await record_access(
        session,
        AccessAction.UPDATE,
        _on_account(
            user,
            "doctor_linked" if doctor_id else "doctor_unlinked",
            doctor=str(doctor_id or before),
        ),
    )
    return user


async def change_password(
    session: AsyncSession,
    actor: CurrentUser,
    *,
    current: str,
    code: str,
    new: str,
    now: datetime,
) -> bool:
    """False when the current password or the code is wrong; the caller commits either way.

    The new password is looked at first: refusing it afterwards would roll back the step that
    marks the code as used.
    """
    user = await session.get_one(User, actor.id)
    problem = passwords.problem_with(new, email=user.email)
    if problem is not None:
        raise AccountError(problem)
    if not await verify_step_up(session, actor, password=current, code=code, now=now):
        return False
    user.password_hash = await passwords.hash_password(new)
    await revoke_sessions(session, user, now=now, keep=actor.session_id)
    await record_access(session, AccessAction.UPDATE, _on_account(user, "password"))
    return True


async def active_admins(session: AsyncSession, *, clinic_id: uuid.UUID) -> int:
    """Administrators who can sign in: what a second approver needs to exist."""
    count = await session.scalar(
        select(func.count())
        .select_from(User)
        .where(
            User.clinic_id == clinic_id,
            User.role == UserRole.CLINIC_ADMIN,
            User.disabled_at.is_(None),
            User.password_hash.is_not(None),
        )
    )
    return int(count or 0)
