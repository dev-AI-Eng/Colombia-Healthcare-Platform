"""Accounts, the second factor and sessions, each rule as the attack or mistake it stops.

The people here sign in for real: a password through scrypt and a code computed from the
secret, over HTTP, against the database.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts import passwords, service, totp
from src.accounts.models import User, UserRole, UserSession
from src.api.dependencies import SESSION_COOKIE
from src.audit.context import AuditContext
from src.audit.models import AccessLogEntry
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.exports.service import SECOND_APPROVER_SETTING
from src.registry.models import Clinic
from tests.integration.factories import Graph, create_graph, scope_client, sign_in

PASSWORD = "una frase larga con ñ"
EMAIL = "Laura.Gomez@clinica.example"


@pytest.fixture(scope="module")
def password_hash() -> str:
    """Computed once: half a second of work that no test here is about."""
    return passwords._hash(PASSWORD)


@pytest.fixture
async def account(session: AsyncSession, password_hash: str) -> tuple[Graph, User]:
    """An activated administrator with a password and an authenticator, not signed in."""
    graph = await create_graph(session)
    user = await session.get_one(User, graph.admin.id)
    user.email, user.email_bidx = EMAIL, service.blind_index(EMAIL)
    user.password_hash = password_hash
    user.totp_secret = totp.new_secret()
    await session.commit()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    return graph, user


def code(user: User, *, steps: int = 0) -> str:
    """What the person's phone shows now, or `steps` half-minutes from now."""
    assert user.totp_secret is not None
    now = int(datetime.now(UTC).timestamp()) + steps * 30
    return totp._totp(user.totp_secret).generate(now).decode()


def post(client: TestClient, path: str, **body: str) -> Any:
    return client.post(path, json=body)


def enter(client: TestClient, user: User, *, steps: int = 0) -> Any:
    first = post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD)
    assert first.status_code == 200, first.text
    return post(client, "/auth/second-factor", code=code(user, steps=steps))


async def entries(session: AsyncSession, action: str) -> list[AccessLogEntry]:
    found = await session.scalars(
        select(AccessLogEntry).where(AccessLogEntry.action == action).order_by(AccessLogEntry.id)
    )
    return list(found)


# ------------------------------------------------------------------ signing in


async def test_a_password_and_a_code_open_a_session(
    account: tuple[Graph, User], client: TestClient, session: AsyncSession
) -> None:
    graph, user = account
    answer = enter(client, user)

    assert answer.status_code == 200, answer.text
    assert answer.json()["user"]["role"] == "clinic_admin"
    assert answer.json()["clinic"]["id"] == str(graph.clinic_id)
    assert client.get("/review/patients").json()["total"] == 1
    [entry] = await entries(session, "sign_in")
    assert (entry.actor_id, entry.clinic_id, entry.outcome) == (str(user.id), graph.clinic_id, None)


async def test_the_password_alone_opens_nothing(
    account: tuple[Graph, User], client: TestClient
) -> None:
    """The cookie set by the first step is not a session."""
    assert post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD).status_code == 200
    assert client.cookies.get(SESSION_COOKIE)

    assert client.get("/auth/session").status_code == 401
    assert client.get("/review/patients").status_code == 401


async def test_the_cookie_changes_when_the_code_is_accepted(
    account: tuple[Graph, User], client: TestClient
) -> None:
    """Whoever saw the first cookie, before the code, holds nothing afterwards."""
    _, user = account
    post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD)
    before = client.cookies[SESSION_COOKIE]
    assert post(client, "/auth/second-factor", code=code(user)).status_code == 200
    after = client.cookies[SESSION_COOKIE]

    assert before != after
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, before)
    assert client.get("/auth/session").status_code == 401


async def test_every_refusal_reads_the_same(
    account: tuple[Graph, User], client: TestClient, session: AsyncSession
) -> None:
    """A wrong password, an unknown address and a disabled account: one answer."""
    _, user = account
    wrong = post(client, "/auth/sign-in", email=EMAIL, password="no es esta")
    unknown = post(client, "/auth/sign-in", email="nadie@clinica.example", password=PASSWORD)
    user.disabled_at = datetime.now(UTC)
    await session.commit()
    disabled = post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD)

    assert {r.status_code for r in (wrong, unknown, disabled)} == {401}
    assert wrong.json() == unknown.json() == disabled.json()


async def test_the_address_is_found_however_it_is_typed(
    account: tuple[Graph, User], client: TestClient
) -> None:
    typed = "  laura.gomez@CLINICA.example "
    assert post(client, "/auth/sign-in", email=typed, password=PASSWORD).status_code == 200


async def test_five_failures_lock_the_account_whichever_factor_fails(
    account: tuple[Graph, User], client: TestClient, session: AsyncSession
) -> None:
    """Three wrong codes and two wrong passwords: knowing the password must not buy
    unlimited guesses at the code."""
    graph, user = account
    post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD)
    for _ in range(3):
        assert post(client, "/auth/second-factor", code="000000").status_code == 401
    for _ in range(2):
        post(client, "/auth/sign-in", email=EMAIL, password="no es esta")

    assert post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD).status_code == 401
    denied = [e for e in await entries(session, "sign_in") if e.outcome == "denied"]
    assert [e.detail and e.detail["factor"] for e in denied] == ["code"] * 3 + ["password"] * 2
    assert denied[-1].detail == {"factor": "password", "locked": True}

    # The lock ends by itself.
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    await session.execute(
        update(User).where(User.id == user.id).values(locked_until=datetime.now(UTC))
    )
    await session.commit()
    assert enter(client, user).status_code == 200


async def test_attempts_against_a_locked_account_do_not_fill_the_audit_log(
    account: tuple[Graph, User], client: TestClient, session: AsyncSession
) -> None:
    for _ in range(9):
        post(client, "/auth/sign-in", email=EMAIL, password="no es esta")
    assert len(await entries(session, "sign_in")) == 5


async def test_a_code_works_once(account: tuple[Graph, User], client: TestClient) -> None:
    """Read over a shoulder, it is worth nothing once its owner has used it."""
    _, user = account
    used = code(user)
    post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD)
    assert post(client, "/auth/second-factor", code=used).status_code == 200

    post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD)
    assert post(client, "/auth/second-factor", code=used).status_code == 401


@pytest.mark.parametrize(("steps", "accepted"), [(-1, True), (1, True), (3, False), (-3, False)])
async def test_a_phone_a_little_off_still_works(
    account: tuple[Graph, User], client: TestClient, steps: int, accepted: bool
) -> None:
    _, user = account
    assert (enter(client, user, steps=steps).status_code == 200) is accepted


async def test_signing_in_is_limited_per_address(
    account: tuple[Graph, User], client: TestClient
) -> None:
    """The lock protects one account; this is one address trying many."""
    answers = {
        post(client, "/auth/activation", token=f"{'x' * 20}{n}").status_code for n in range(25)
    }
    assert answers == {404, 429}
    assert client.get("/healthz").status_code == 200


# -------------------------------------------------------------------- sessions


@pytest.mark.parametrize(
    "change",
    [
        {"expires_at": datetime(2026, 1, 1, tzinfo=UTC)},
        {"last_seen_at": datetime(2026, 1, 1, tzinfo=UTC)},
        {"revoked_at": datetime(2026, 1, 1, tzinfo=UTC)},
        {"second_factor_at": None},
    ],
    ids=["expired", "idle", "revoked", "half open"],
)
async def test_a_session_that_ended_opens_nothing(
    session: AsyncSession, client: TestClient, change: dict[str, Any]
) -> None:
    graph = await create_graph(session)
    await session.execute(
        update(UserSession).where(UserSession.user_id == graph.admin.id).values(**change)
    )
    await session.commit()
    scope_client(client, graph)
    assert client.get("/review/patients").status_code == 401


async def test_signing_out_ends_the_session_on_the_server(
    session: AsyncSession, client: TestClient
) -> None:
    """Deleting the cookie would leave it usable by whoever copied it."""
    graph = await create_graph(session)
    await session.commit()
    scope_client(client, graph)
    assert client.delete("/auth/session").status_code == 204

    scope_client(client, graph)
    assert client.get("/auth/session").status_code == 401
    assert len(await entries(session, "sign_out")) == 1


async def test_a_disabled_account_loses_its_open_session(
    session: AsyncSession, client: TestClient
) -> None:
    graph = await create_graph(session)
    await session.commit()
    scope_client(client, graph)
    assert client.post(f"/review/users/{graph.staff.id}/disable").status_code == 200

    sign_in(client, graph.staff)
    assert client.get("/review/patients").status_code == 401


async def test_the_session_table_holds_no_usable_token(session: AsyncSession) -> None:
    graph = await create_graph(session)
    stored = await session.scalar(
        select(UserSession.token_hash).where(UserSession.user_id == graph.admin.id)
    )
    assert stored is not None
    assert graph.admin.token.encode() not in stored


# ----------------------------------------------------------------------- roles


@pytest.mark.parametrize(
    "path",
    [
        "/review/audit-log",
        "/review/audit-log/verify",
        "/review/users",
        "/review/reports/summary",
        "/review/reports/zones",
        "/review/reports/doctors",
        "/onboarding/profiles",
    ],
)
async def test_reception_is_refused_what_belongs_to_administration(
    session: AsyncSession, client: TestClient, path: str
) -> None:
    graph = await create_graph(session)
    await session.commit()
    sign_in(client, graph.staff)

    answer = client.get(path)

    assert answer.status_code == 403, answer.text
    [entry] = [e for e in await entries(session, "read") if e.outcome == "denied"]
    assert (entry.actor_id, entry.resource, entry.resource_id) == (
        str(graph.staff.id),
        "admin_route",
        path,
    )


async def test_reception_keeps_what_it_works_with(
    session: AsyncSession, client: TestClient
) -> None:
    graph = await create_graph(session)
    await session.commit()
    sign_in(client, graph.staff)
    for path in ("patients", "appointments", "doctors", "escalations", "reports/follow-up"):
        assert client.get(f"/review/{path}").status_code == 200, path


# ----------------------------------------------------- activation and accounts


async def test_an_invited_person_chooses_their_own_password_and_signs_in(
    session: AsyncSession, client: TestClient
) -> None:
    graph = await create_graph(session)
    await session.commit()
    scope_client(client, graph)
    created = client.post(
        "/review/users",
        json={"full_name": "Pedro Peña", "email": "pedro@clinica.example", "role": "staff"},
    )
    assert created.status_code == 201, created.text
    assert created.json()["user"]["status"] == "invited"
    token = created.json()["activation_token"]

    client.cookies.clear()
    page = post(client, "/auth/activation", token=token).json()
    assert (page["full_name"], page["email"]) == ("Pedro Peña", "pedro@clinica.example")
    assert page["totp_qr"].startswith("data:image/svg+xml")
    # Opening it twice shows the same code to scan, or the first scan would be useless.
    assert (
        post(client, "/auth/activation", token=token).json()["totp_secret"] == (page["totp_secret"])
    )

    now = datetime.now(UTC)
    first_code = totp._totp(page["totp_secret"]).generate(int(now.timestamp())).decode()
    done = post(
        client, "/auth/activation/complete", token=token, password=PASSWORD, code=first_code
    )
    assert done.status_code == 204, done.text
    # The link is spent, and so is the code that proved the phone.
    assert post(client, "/auth/activation", token=token).status_code == 404
    post(client, "/auth/sign-in", email="pedro@clinica.example", password=PASSWORD)
    assert post(client, "/auth/second-factor", code=first_code).status_code == 401
    later = totp._totp(page["totp_secret"]).generate(int(now.timestamp()) + 30).decode()
    assert post(client, "/auth/second-factor", code=later).json()["user"]["role"] == "staff"


@pytest.mark.parametrize(
    "password",
    ["corta", "aaaaaaaaaaaaaaaa", "pedro-2026-larga", "x" * 129],
    ids=["short", "one letter", "contains the address", "too long"],
)
async def test_a_weak_password_is_refused_and_the_link_survives(
    session: AsyncSession, client: TestClient, password: str
) -> None:
    graph = await create_graph(session)
    await session.commit()
    scope_client(client, graph)
    token = client.post(
        "/review/users",
        json={"full_name": "Pedro Peña", "email": "pedro@clinica.example", "role": "staff"},
    ).json()["activation_token"]
    secret = post(client, "/auth/activation", token=token).json()["totp_secret"]
    good = totp._totp(secret).generate(int(datetime.now(UTC).timestamp())).decode()

    refused = post(client, "/auth/activation/complete", token=token, password=password, code=good)

    assert refused.status_code == 422, refused.text
    assert post(client, "/auth/activation", token=token).status_code == 200


async def test_an_expired_link_opens_nothing(session: AsyncSession, client: TestClient) -> None:
    graph = await create_graph(session)
    await session.commit()
    scope_client(client, graph)
    created = client.post(f"/review/users/{graph.staff.id}/reset").json()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    await session.execute(
        update(User)
        .where(User.id == graph.staff.id)
        .values(activation_expires_at=datetime.now(UTC) - timedelta(seconds=1))
    )
    await session.commit()
    assert post(client, "/auth/activation", token=created["activation_token"]).status_code == 404


async def test_a_reset_takes_away_everything_the_person_had(
    account: tuple[Graph, User], client: TestClient, session: AsyncSession
) -> None:
    """For a lost phone: whoever has it holds a session, and may know the password."""
    graph, user = account
    other = await _second_admin(session, graph)
    sign_in(client, other)
    assert client.post(f"/review/users/{user.id}/reset").status_code == 200

    scope_client(client, graph)
    assert client.get("/auth/session").status_code == 401
    client.cookies.clear()
    assert post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD).status_code == 401


async def _second_admin(session: AsyncSession, graph: Graph) -> Any:
    from tests.integration.factories import sign_in_account

    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    other = await sign_in_account(session, graph.clinic_id, full_name="Otra Admin")
    await session.commit()
    return other


@pytest.mark.parametrize("change", ["disable", "reset", "role"])
async def test_nobody_changes_their_own_account_here(
    session: AsyncSession, client: TestClient, change: str
) -> None:
    """Which is what keeps an administrator in every clinic."""
    graph = await create_graph(session)
    await session.commit()
    scope_client(client, graph)
    answer = client.post(f"/review/users/{graph.admin.id}/{change}", json={"role": "staff"})
    assert answer.status_code == 409, answer.text


async def test_an_administrator_demoted_meanwhile_changes_nothing(
    session: AsyncSession, staff_context: AuditContext
) -> None:
    """Two administrators demoting each other at once must not leave a clinic with none.

    The second one's request passed its role check before the first one's change landed;
    under the lock it is read again.
    """
    graph = await create_graph(session)
    other = await _second_admin(session, graph)
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    late = service.CurrentUser(
        id=other.id,
        clinic_id=graph.clinic_id,
        full_name="Otra Admin",
        role=UserRole.CLINIC_ADMIN,
        session_id=uuid.uuid4(),
        expires_at=datetime.now(UTC),
    )
    await session.execute(update(User).where(User.id == other.id).values(role=UserRole.STAFF))
    with pytest.raises(service.AccountError):
        await service.set_role(
            session, late, graph.admin.id, role=UserRole.STAFF, now=datetime.now(UTC)
        )


async def test_another_clinics_account_does_not_exist(
    session: AsyncSession, client: TestClient
) -> None:
    mine = await create_graph(session)
    theirs = await create_graph(session, name="Otra clínica")
    await session.commit()
    scope_client(client, mine)

    listed = {user["id"] for user in client.get("/review/users").json()}
    assert listed == {str(mine.admin.id), str(mine.staff.id)}
    for change in ("disable", "enable", "reset"):
        assert client.post(f"/review/users/{theirs.staff.id}/{change}").status_code == 404


async def test_an_address_belongs_to_one_account_across_clinics(
    account: tuple[Graph, User], client: TestClient, session: AsyncSession
) -> None:
    """It is what says which clinic is signing in. The refusal must not break the request."""
    other = await create_graph(session, name="Otra clínica")
    await session.commit()
    scope_client(client, other)
    body = {"full_name": "Laura Gómez", "email": EMAIL.upper(), "role": "staff"}
    answer = client.post("/review/users", json=body)
    assert answer.status_code == 409, answer.text
    assert "ya tiene una cuenta" in answer.json()["detail"]


# --------------------------------------------------------- one's own password


async def test_changing_the_password_ends_the_other_sessions(
    account: tuple[Graph, User], client: TestClient
) -> None:
    graph, user = account
    assert enter(client, user, steps=-1).status_code == 200
    changed = post(
        client,
        "/auth/password",
        current_password=PASSWORD,
        code=code(user),
        new_password="otra frase distinta",
    )
    assert changed.status_code == 204, changed.text
    assert client.get("/auth/session").status_code == 200

    scope_client(client, graph)  # the session this account had elsewhere
    assert client.get("/auth/session").status_code == 401


async def test_an_open_session_is_not_a_place_to_guess_a_password(
    account: tuple[Graph, User], client: TestClient, session: AsyncSession
) -> None:
    graph, _ = account
    scope_client(client, graph)
    for _ in range(5):
        refused = post(
            client,
            "/auth/password",
            current_password="no es esta",
            code="000000",
            new_password="otra frase distinta",
        )
        # Not a 401, which would send a person who is signed in to sign in again.
        assert refused.status_code == 403, refused.text
    client.cookies.clear()
    assert post(client, "/auth/sign-in", email=EMAIL, password=PASSWORD).status_code == 401
    assert len(await entries(session, "sign_in")) == 5


# -------------------------------------------------------------- the operator


def _operator(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> Callable[..., tuple[int, str]]:
    from src.accounts import manage

    def run(*argv: str) -> tuple[int, str]:
        exit_code = manage.main(list(argv))
        out = capsys.readouterr()
        return exit_code, out.out + out.err

    return run


def test_the_operator_creates_a_clinic_that_can_send_a_message(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, client: TestClient
) -> None:
    run = _operator(monkeypatch, capsys)
    arguments = [
        "create-clinic", "--name", "Clínica Nueva", "--address", "Calle 1 # 2-3",
        "--admin-name", "Ana Ruiz", "--admin-email", "ana@nueva.example",
    ]  # fmt: skip
    with pytest.raises(SystemExit):  # the phone is required
        run(*arguments)
    exit_code, output = run(*arguments, "--phone", "not a phone")
    assert (exit_code, "not a valid" in output) == (1, True)
    exit_code, output = run(*arguments, "--phone", "601 555 0101")
    assert exit_code == 0, output

    token = output.strip().rsplit("#", 1)[1]
    page = post(client, "/auth/activation", token=token)
    assert page.json()["clinic_name"] == "Clínica Nueva"


async def test_the_operator_adds_an_appointment_type(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, session: AsyncSession
) -> None:
    import asyncio

    graph = await create_graph(session)
    await session.commit()
    run = _operator(monkeypatch, capsys)

    async def add(name: str, minutes: str) -> int:
        clinic = str(graph.clinic_id)
        arguments = ("--clinic", clinic, "--name", name, "--minutes", minutes)
        return (await asyncio.to_thread(run, "add-appointment-type", *arguments))[0]

    assert await add("Terapia física", "45") == 0
    assert await add("terapia  física", "45") == 1, "the same name twice"
    assert await add("Otra", "7") == 1


async def test_the_operator_connects_a_number_to_one_clinic_only(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, session: AsyncSession
) -> None:
    """The webhook finds the clinic by this number, so two clinics may never share one."""
    import asyncio

    from src.api.webhooks.whatsapp import _clinic_for

    first, second = await create_graph(session), await create_graph(session)
    await session.commit()
    run = _operator(monkeypatch, capsys)

    async def connect(graph: Graph, number: str) -> tuple[int, str]:
        return await asyncio.to_thread(
            run, "connect-whatsapp", "--clinic", str(graph.clinic_id), "--number-id", number
        )

    assert (await connect(first, "+57 300 123 4567"))[0] == 1
    exit_code, output = await connect(first, "111222333")
    assert exit_code == 0, output
    assert await _clinic_for("111222333") == first.clinic_id
    exit_code, output = await connect(second, "111222333")
    assert exit_code == 1 and "already connected" in output, output
    assert await _clinic_for("111222333") == first.clinic_id


async def test_restoring_an_administrator_records_who_checked(
    account: tuple[Graph, User],
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    session: AsyncSession,
) -> None:
    import asyncio

    run = _operator(monkeypatch, capsys)
    exit_code, output = await asyncio.to_thread(
        run, "restore-access", "--email", EMAIL, "--verified-by", "H. N., videollamada"
    )
    assert exit_code == 0, output
    [entry] = [e for e in await entries(session, "update") if e.actor_id == "operator"]
    assert entry.detail == {"event": "access_restored", "verified_by": "H. N., videollamada"}
    assert entry.clinic_id == account[0].clinic_id


async def test_only_the_operator_drops_the_second_approver(
    account: tuple[Graph, User],
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    session: AsyncSession,
) -> None:
    import asyncio

    clinic_id = account[0].clinic_id
    clinic = await session.get_one(Clinic, clinic_id)
    clinic.settings = {**clinic.settings, SECOND_APPROVER_SETTING: True}
    await session.commit()
    run = _operator(monkeypatch, capsys)
    exit_code, output = await asyncio.to_thread(
        run, "drop-second-approver", "--clinic", str(clinic_id), "--verified-by", "Las dos, acta 3"
    )
    assert exit_code == 0, output
    [entry] = [e for e in await entries(session, "update") if e.actor_id == "operator"]
    assert entry.detail == {"changed": SECOND_APPROVER_SETTING, "verified_by": "Las dos, acta 3"}
    await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
    clinic = await session.get_one(Clinic, clinic_id, populate_existing=True)
    assert clinic.settings[SECOND_APPROVER_SETTING] is False


async def test_the_lookups_answer_only_which_clinic(session: AsyncSession) -> None:
    """They read past the clinic policy, so what they return is all that matters."""
    graph = await create_graph(session)
    await session.commit()
    digest = service._digest(graph.admin.token)
    # No scope is bound: the ordinary read finds nothing, the function finds the clinic.
    assert await session.scalar(select(func.count()).select_from(UserSession)) == 0
    assert await session.scalar(select(func.app.clinic_of_session(digest))) == graph.clinic_id
    assert await session.scalar(select(func.app.clinic_of_session(b"x"))) is None


async def test_the_administrator_says_which_doctor_an_account_is(
    session: AsyncSession, client: TestClient
) -> None:
    graph = await create_graph(session)
    second = await _second_admin(session, graph)
    await session.commit()
    sign_in(client, graph.admin)
    doctor = {"doctor_id": str(graph.doctor_id)}
    url = "/review/users/{}/doctor"
    # Not one's own: an administrator would become the doctor who approves.
    assert client.post(url.format(graph.admin.id), json=doctor).status_code == 409
    unknown = {"doctor_id": str(uuid.uuid4())}
    assert client.post(url.format(graph.staff.id), json=unknown).status_code == 409

    linked = client.post(url.format(graph.staff.id), json=doctor)
    assert linked.json()["doctor_id"] == str(graph.doctor_id), linked.text
    # One account for each doctor.
    assert client.post(url.format(second.id), json=doctor).status_code == 409
    sign_in(client, graph.staff)
    assert client.get("/auth/session").json()["user"]["doctor_id"] == str(graph.doctor_id)

    # Closing the account takes the doctor away, and reopening it does not give them back.
    sign_in(client, graph.admin)
    for change in ("disable", "enable"):
        answer = client.post(f"/review/users/{graph.staff.id}/{change}")
        assert answer.json()["doctor_id"] is None
    assert client.post(url.format(second.id), json=doctor).status_code == 200
