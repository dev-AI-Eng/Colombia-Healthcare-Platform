"""Nothing about a clinic is served to somebody who has not signed in. No database is needed:
the request is refused before any query runs.

The routes come from the application itself, so one added later without a guard fails here."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.dependencies import SIGN_IN_FIRST
from src.api.server import UnsafeBindError, check_bind_address
from src.bootstrap import ProvisioningError, reset_database
from src.core.config import Settings, get_settings

STRONG = "s" * 40

#: What answers without a session, and why. Everything else is a 401.
PUBLIC = {
    "/healthz",  # a load balancer's probe
    "/readyz",
    "/webhooks/whatsapp",  # Meta, which proves itself with a signature or the verify token
    "/auth/sign-in",
    "/auth/second-factor",
    "/auth/activation",
    "/auth/activation/complete",
    # The telemedicine join link: the unguessable token is the authority, not a session.
    "/telemedicine/join/{clinic_id}/{token}",
}


def _deployed(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        phi_encryption_key=STRONG,
        phi_blind_index_key=STRONG,
        audit_chain_key=STRONG,
        postgres_password="owner-secret",
        app_db_password="runtime-secret",
        postgres_sslmode="verify-full",
        **overrides,  # type: ignore[arg-type]
    )


@pytest.fixture(params=["ci", "staging", "production"])
def app(request: pytest.FixtureRequest) -> Iterator[FastAPI]:
    app = create_app()
    if request.param != "ci":
        settings = _deployed(app_env=request.param)
        app.dependency_overrides[get_settings] = lambda: settings
    yield app


def _routes(app: FastAPI) -> set[tuple[str, str]]:
    """Every route the application answers, as (method, path)."""
    return {
        (method, str(route.path))
        for route in iter_route_contexts(app.routes)
        if isinstance(route.original_route, APIRoute)
        for method in route.methods or ()
    }


def test_every_route_refuses_a_request_without_a_session(app: FastAPI) -> None:
    guarded = [route for route in _routes(app) if route[1] not in PUBLIC]
    assert len(guarded) > 50, "the routes were not found, so this would prove nothing"
    client = TestClient(app)  # no lifespan: starting up would look for a database
    for method, template in guarded:
        path = template
        while "{" in path:
            start, end = path.index("{"), path.index("}")
            path = path[:start] + str(uuid.uuid4()) + path[end + 1 :]
        for headers in ({}, {"Cookie": "clinic_session="}):
            response = client.request(method, path, headers=headers)
            assert response.status_code == 401, (method, template, response.text)
            assert response.json()["detail"] == SIGN_IN_FIRST


def test_the_public_list_names_only_routes_that_exist() -> None:
    """A renamed route must not leave an exception behind for something else to use."""
    assert {path for _, path in _routes(create_app())} >= PUBLIC


def test_reset_database_is_refused_outside_synthetic_mode() -> None:
    with pytest.raises(ProvisioningError, match="Refusing to reset"):
        reset_database(_deployed(app_env="production"))


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_loopback_binds_are_allowed(host: str) -> None:
    check_bind_address(host)


@pytest.mark.parametrize(
    "host",
    ["0.0.0.0", "::", "192.168.1.10", "clinic.example.com"],  # noqa: S104 - the point of the test
)
def test_a_developers_api_is_not_published_to_a_network(host: str) -> None:
    with pytest.raises(UnsafeBindError, match="developer's machine"):
        check_bind_address(host)


def test_a_deployed_api_may_listen_on_the_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOW_REAL_PATIENT_DATA", "true")
    get_settings.cache_clear()
    try:
        check_bind_address("0.0.0.0")  # noqa: S104 - the point of the test
    finally:
        get_settings.cache_clear()
