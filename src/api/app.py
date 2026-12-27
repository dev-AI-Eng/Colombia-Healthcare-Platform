"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.api import auth, health
from src.api.documents import router as documents_router
from src.api.middleware import (
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
    UnhandledErrorMiddleware,
)
from src.api.onboarding import router as onboarding_router
from src.api.review import router as review_router
from src.api.surgical import approvals as surgical_approvals_router
from src.api.surgical import router as surgical_router
from src.api.telemedicine import public_router as telemedicine_public_router
from src.api.telemedicine import router as telemedicine_router
from src.api.webhooks.whatsapp import router as whatsapp_router
from src.api.wellness import router as wellness_router
from src.audit.service import anchor_chain, write_external_anchor
from src.core.config import get_settings
from src.core.db import dispose_engine, get_sessionmaker
from src.core.logging import configure_logging, get_logger
from src.core.ratelimit import InProcessRateLimiter

#: Sized for the JSON bodies the API accepts (a mapping, a correction). The
#: upload route is exempt and enforces its own, larger limit while streaming.
MAX_REQUEST_BODY_BYTES = 1_000_000

#: The exact paths that receive a file rather than a JSON body. Matched exactly,
#: so the JSON sub-routes under `/onboarding/uploads/...` stay bounded.
UPLOAD_PATHS = ("/onboarding/uploads", "/onboarding/upload", "/documents")

#: The routes that test a password, a code or an activation link. They have a strict limit
#: of their own on top of the general one (`Settings.SIGN_IN_RATE_LIMIT`). The routes that
#: re-check a signed-in person are not here: the account's own lock bounds those.
SIGN_IN_PATHS = frozenset(
    {"/auth/sign-in", "/auth/second-factor", "/auth/activation", "/auth/activation/complete"}
)

#: Host headers the API answers to in synthetic-data mode. A browser reaching loopback from
#: another origin sends that origin's name, so the name is what rejects it.
#: Ports are stripped by TrustedHostMiddleware before matching.
#:
#: `testserver` is Starlette's name for an in-process client. It is included
#: because it resolves to nothing in DNS, so no browser can send it and no
#: rebinding attack can use it -- a rebinding host has to resolve to 127.0.0.1
#: to arrive at all. Leaving it out would make every test talk to a different
#: app than the one that ships.
LOOPBACK_HOSTS = ["127.0.0.1", "localhost", "::1", "[::1]", "testserver"]

log = get_logger(__name__)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    log.info(
        "startup",
        app_env=settings.app_env,
        allow_real_patient_data=settings.allow_real_patient_data,
    )
    await _anchor_audit_chain()
    yield
    await _anchor_audit_chain()
    await dispose_engine()


async def _anchor_audit_chain() -> None:
    """Witness the audit chain's tip, so entries written since the last anchor
    cannot be removed unnoticed (see src/audit/service.py).

    The worker anchors every hour; this covers a machine that runs no worker, and
    the moment before the API stops. A failure here must not stop the API from
    serving, so it is logged rather than raised.
    """
    directory = get_settings().audit_anchor_dir
    try:
        async with get_sessionmaker()() as session, session.begin():
            anchor = await anchor_chain(session)
            if directory:
                write_external_anchor(anchor, Path(directory))
    except (SQLAlchemyError, OSError):
        log.exception("audit.anchor_failed")


async def _invalid(_request: Request, error: Exception) -> JSONResponse:
    """What is wrong with a request and where, without repeating what was sent: FastAPI's own
    answer quotes it, and here it may be a patient's document or somebody's password."""
    assert isinstance(error, RequestValidationError)  # noqa: S101 - what it is registered for
    said = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
    return JSONResponse({"detail": said}, status.HTTP_422_UNPROCESSABLE_CONTENT)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    # The OpenAPI document describes every route, so it is served only on a
    # developer's machine.
    interactive_docs = settings.synthetic_data_mode

    app = FastAPI(
        title="Clinic Scheduler API",
        version="0.1.0",
        lifespan=_lifespan,
        docs_url="/docs" if interactive_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if interactive_docs else None,
        exception_handlers={RequestValidationError: _invalid},
    )

    # add_middleware wraps previously added middleware, so the last added runs first.
    app.add_middleware(
        RateLimitMiddleware,
        limiter=InProcessRateLimiter(settings.effective_rate_limit_per_minute),
    )
    app.add_middleware(
        RateLimitMiddleware,
        limiter=InProcessRateLimiter(settings.SIGN_IN_RATE_LIMIT),
        only_paths=SIGN_IN_PATHS,
    )
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=MAX_REQUEST_BODY_BYTES,
        # The upload endpoint bounds the file itself as it streams, so the
        # JSON-sized limit must not also cap a spreadsheet.
        exempt_paths=UPLOAD_PATHS,
    )
    app.add_middleware(UnhandledErrorMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    if settings.synthetic_data_mode:
        # A developer's API is on loopback only, which `server.py` enforces for
        # the socket. The socket is not the whole story: a page on another
        # origin whose DNS resolves to 127.0.0.1 reaches us from the developer's
        # own browser, carrying its own Host header. Requiring a loopback Host
        # closes that.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOOPBACK_HOSTS)
    elif settings.allowed_hosts:
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=[host.strip() for host in settings.allowed_hosts.split(",")],
        )
    app.add_middleware(RequestContextMiddleware)

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(review_router)
    app.include_router(onboarding_router)
    app.include_router(documents_router)
    app.include_router(surgical_router)
    app.include_router(surgical_approvals_router)
    app.include_router(telemedicine_router)
    app.include_router(telemedicine_public_router)
    app.include_router(wellness_router)
    app.include_router(whatsapp_router)
    return app
