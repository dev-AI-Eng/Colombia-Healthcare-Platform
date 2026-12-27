"""Signing in and out, and finishing an account from its activation link, at /auth.

The dashboard's server calls these; a browser never does. Failures are *returned* and not
raised, because raising rolls the transaction back and the failure count with it (see
src/accounts/service.py).

The routes that test a secret share a strict limit per address (`SIGN_IN_PATHS` in app.py).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated, Final

from fastapi import APIRouter, Cookie, HTTPException, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.accounts import service as accounts
from src.accounts.models import User
from src.accounts.service import AccountError, CurrentUser
from src.api.dependencies import SESSION_COOKIE, SessionDep, SettingsDep, UserDep
from src.core.config import Settings
from src.registry.models import Clinic

router = APIRouter(prefix="/auth", tags=["sign-in"])

#: One sentence for every way a sign-in fails. It says that a lock exists, so a person
#: locked out knows to wait, without saying whether this account is locked.
SIGN_IN_REFUSED: Final = "Correo o contraseña incorrectos. Después de 5 intentos fallidos la cuenta se bloquea 15 minutos."
CODE_REFUSED: Final = (
    "El código no es correcto o ya se usó. Espere a que la aplicación muestre uno nuevo."
)
LINK_REFUSED: Final = (
    "Este enlace ya se usó o venció. Pida uno nuevo a la administración de su clínica."
)
STEP_UP_REFUSED: Final = (
    "La contraseña o el código no son correctos. Si acaba de usar un código, espere el siguiente."
)

# Bounded so a request cannot make the hash work on a megabyte.
Password = Annotated[str, Field(min_length=1, max_length=200)]
Code = Annotated[str, Field(pattern=r"^\d{6}$", description="The six digits the app shows")]
Token = Annotated[str, Field(min_length=20, max_length=100)]


class SignInIn(BaseModel):
    email: Annotated[str, Field(min_length=3, max_length=254)]
    password: Password


class SecondFactorIn(BaseModel):
    code: Code


class ActivationIn(BaseModel):
    token: Token


class ActivationCompleteIn(BaseModel):
    token: Token
    password: Password
    code: Code


class PasswordIn(BaseModel):
    current_password: Password
    code: Code
    new_password: Password


class NextStep(BaseModel):
    #: Always `second_factor`: no role signs in with a password alone.
    next: str = "second_factor"


class SessionUserOut(BaseModel):
    id: uuid.UUID
    full_name: str
    email: str
    role: str
    #: The doctor they are, if any: whose surgeries they approve.
    doctor_id: uuid.UUID | None


class SessionClinicOut(BaseModel):
    id: uuid.UUID
    name: str


class SessionOut(BaseModel):
    user: SessionUserOut
    clinic: SessionClinicOut
    expires_at: datetime


class EnrolmentOut(BaseModel):
    full_name: str
    email: str
    clinic_name: str
    #: For typing by hand when the camera cannot read the code.
    totp_secret: str
    #: An SVG data URI.
    totp_qr: str


def _set_cookie(response: Response, settings: Settings, *, token: str, seconds: int) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=seconds,
        httponly=True,
        samesite="lax",
        # A browser drops a Secure cookie that arrives over http, which is how a
        # developer's machine runs.
        secure=not settings.synthetic_data_mode,
    )


async def _describe(session: SessionDep, user: CurrentUser) -> SessionOut:
    account = await session.get_one(User, user.id)
    clinic = await session.get_one(Clinic, user.clinic_id)
    return SessionOut(
        user=SessionUserOut(
            id=user.id,
            full_name=user.full_name,
            email=account.email,
            role=user.role,
            doctor_id=user.doctor_id,
        ),
        clinic=SessionClinicOut(id=clinic.id, name=clinic.name),
        expires_at=user.expires_at,
    )


def _refusal(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status_code)


@router.post("/sign-in", response_model=NextStep, summary="Check an e-mail and a password")
async def sign_in(
    body: SignInIn, response: Response, session: SessionDep, settings: SettingsDep
) -> NextStep | JSONResponse:
    """Set a cookie that is worth nothing until the code is confirmed."""
    token = await accounts.sign_in(
        session, email=body.email, password=body.password, now=datetime.now(UTC)
    )
    if token is None:
        return _refusal(status.HTTP_401_UNAUTHORIZED, SIGN_IN_REFUSED)
    _set_cookie(response, settings, token=token, seconds=int(accounts.CODE_WINDOW.total_seconds()))
    return NextStep()


@router.post("/second-factor", response_model=SessionOut, summary="Complete a sign-in")
async def second_factor(
    body: SecondFactorIn,
    response: Response,
    session: SessionDep,
    settings: SettingsDep,
    token: Annotated[str | None, Cookie(alias=SESSION_COOKIE)] = None,
) -> SessionOut | JSONResponse:
    completed = (
        await accounts.confirm_second_factor(
            session, token=token, code=body.code, now=datetime.now(UTC)
        )
        if token
        else None
    )
    if completed is None:
        return _refusal(status.HTTP_401_UNAUTHORIZED, CODE_REFUSED)
    fresh, user = completed
    _set_cookie(response, settings, token=fresh, seconds=int(accounts.LIFETIME.total_seconds()))
    return await _describe(session, user)


@router.get("/session", response_model=SessionOut, summary="Who is signed in")
async def read_session(session: SessionDep, user: UserDep) -> SessionOut:
    return await _describe(session, user)


@router.delete("/session", status_code=status.HTTP_204_NO_CONTENT, summary="Sign out")
async def sign_out(response: Response, session: SessionDep, user: UserDep) -> None:
    """End the session on the server. Deleting the cookie alone would leave it usable."""
    await accounts.sign_out(session, user, now=datetime.now(UTC))
    response.delete_cookie(SESSION_COOKIE)


@router.post("/activation", response_model=EnrolmentOut, summary="Open an activation link")
async def open_activation(body: ActivationIn, session: SessionDep) -> EnrolmentOut:
    enrolment = await accounts.begin_activation(session, token=body.token, now=datetime.now(UTC))
    if enrolment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, LINK_REFUSED)
    return EnrolmentOut(
        full_name=enrolment.full_name,
        email=enrolment.email,
        clinic_name=enrolment.clinic_name,
        totp_secret=enrolment.totp_secret,
        totp_qr=enrolment.totp_qr,
    )


@router.post(
    "/activation/complete",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Choose the password and confirm the second factor",
)
async def complete_activation(body: ActivationCompleteIn, session: SessionDep) -> None:
    try:
        done = await accounts.complete_activation(
            session,
            token=body.token,
            password=body.password,
            code=body.code,
            now=datetime.now(UTC),
        )
    except AccountError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, error.detail_es) from error
    if not done:
        raise HTTPException(status.HTTP_404_NOT_FOUND, LINK_REFUSED)


@router.post(
    "/password",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    summary="Change one's own password",
)
async def change_password(body: PasswordIn, session: SessionDep, user: UserDep) -> Response | None:
    """Ends every other session of the account.

    A wrong password here is a 403 and not a 401: the session is fine, and a 401 would send
    the person to sign in again.
    """
    try:
        changed = await accounts.change_password(
            session,
            user,
            current=body.current_password,
            code=body.code,
            new=body.new_password,
            now=datetime.now(UTC),
        )
    except AccountError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, error.detail_es) from error
    if not changed:
        return _refusal(status.HTTP_403_FORBIDDEN, STEP_UP_REFUSED)
    return None
