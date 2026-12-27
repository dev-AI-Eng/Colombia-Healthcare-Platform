"""Staff accounts of a clinic, and their sessions (ARCHITECTURE §11.5).

An account belongs to one clinic and has one of two roles. It is never deleted:
the audit log and the appointment history name it, so it is disabled instead,
and the runtime role has no DELETE on either table.

Both tables are under the clinic policy like every other one. Finding out which
clinic a cookie, an e-mail or an activation link belongs to happens before there
is a clinic in scope, through three functions that return only the clinic's id
(migration 0019).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    LargeBinary,
    SmallInteger,
    String,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.core.crypto import EncryptedString
from src.core.db import Base, string_enum


class UserRole(StrEnum):
    #: Runs the clinic's account: reports, audit log, exports, users, settings, import.
    CLINIC_ADMIN = "clinic_admin"
    #: Reception and consulting rooms: the diary, patients (masked) and pending cases.
    STAFF = "staff"


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        # The target of the composite foreign keys that name a user, so the database
        # itself refuses a reference into another clinic (as migration 0009 does).
        UniqueConstraint("clinic_id", "id", name="uq_users_clinic_id_id"),
        ForeignKeyConstraint(
            ["clinic_id", "doctor_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_users_clinic_id_doctor_id_doctors",
        ),
        UniqueConstraint("doctor_id", name="uq_users_doctor_id"),
        # Across clinics: the e-mail alone has to say which account is signing in.
        Index("uq_users_email_bidx", "email_bidx", unique=True),
        Index(
            "uq_users_activation_token_hash",
            "activation_token_hash",
            unique=True,
            postgresql_where=text("activation_token_hash IS NOT NULL"),
        ),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    email: Mapped[str] = mapped_column(EncryptedString)
    email_bidx: Mapped[bytes] = mapped_column(LargeBinary)
    full_name: Mapped[str] = mapped_column(String(200))
    role: Mapped[UserRole] = mapped_column(string_enum(UserRole, "role_valid"))
    # The doctor this person is, when they are one: what lets them approve their own surgeries.
    doctor_id: Mapped[uuid.UUID | None] = mapped_column()
    # Null until the person opens their activation link and chooses one.
    password_hash: Mapped[str | None] = mapped_column(String(200))
    totp_secret: Mapped[str | None] = mapped_column(EncryptedString)
    totp_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The last 30-second step a code was accepted for. A code is good once.
    totp_last_step: Mapped[int | None] = mapped_column(BigInteger)
    failed_attempts: Mapped[int] = mapped_column(SmallInteger, server_default=text("0"))
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # SHA-256 of the link's token. The token itself is shown once and stored nowhere.
    activation_token_hash: Mapped[bytes | None] = mapped_column(LargeBinary)
    activation_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    disabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Null for an account created by the operator command.
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("app.users.id"))
    last_sign_in_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class UserSession(Base):
    """One browser signed in, or half signed in while `second_factor_at` is null."""

    __tablename__ = "user_sessions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "user_id"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_user_sessions_clinic_id_user_id_users",
        ),
        Index("uq_user_sessions_token_hash", "token_hash", unique=True),
        Index("ix_user_sessions_user_id", "user_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    user_id: Mapped[uuid.UUID] = mapped_column()
    # SHA-256 of the cookie: reading this table does not let anyone sign in.
    token_hash: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    second_factor_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
