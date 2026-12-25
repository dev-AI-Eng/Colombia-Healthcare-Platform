"""Accounts and clinics, for whoever runs the server.

    python -m src.accounts.manage create-clinic --name "Clínica X" --phone "601 555 0101" \\
        --address "Calle 1 # 2-3, Bogotá" --admin-name "Ana Ruiz" --admin-email ana@clinica.co
    python -m src.accounts.manage clinics
    python -m src.accounts.manage connect-whatsapp --clinic <id> --number-id 1234567890
    python -m src.accounts.manage invite --clinic <id> --name "Ana Ruiz" --email ana@clinica.co
    python -m src.accounts.manage restore-access --email ana@clinica.co --verified-by "call to ..."

A clinic's administrator creates and resets the accounts of their own staff in the dashboard.
These commands are for what the dashboard cannot do: the first administrator, the clinic's
WhatsApp number, and an administrator who has lost their phone or password with nobody left in
the clinic to reset them (ADR-13: the operator restores the account after checking who is
asking, and never touches the data).

An activation link is printed once. Hand it over by a channel that identifies the person.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

import phonenumbers
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts import service as accounts
from src.accounts.models import User, UserRole
from src.accounts.service import AccountError, Invitation
from src.audit.context import AccessAction, ActorKind, AuditContext, audit_context
from src.audit.service import Access, record_access
from src.channels.cloud import NUMBER_SETTING
from src.conversation.validator import check_clinic_text
from src.core.config import get_settings
from src.core.crypto import blind_index
from src.core.db import configure_event_loop_policy, dispose_engine, get_sessionmaker
from src.core.logging import configure_logging
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.knowledge import repository as knowledge
from src.knowledge.models import MAX_PROTOCOL_CHARS, ProtocolTopic
from src.registry.models import Clinic, Location
from src.scheduling.booking import DURATIONS
from src.scheduling.models import COMMON_APPOINTMENT_TYPES, AppointmentType

#: `CLINIC_PHONE_SETTING` in src/conversation/appointment_facts.py, which reads it.
_PHONE_SETTING = "public_phone_e164"
#: `SECOND_APPROVER_SETTING` in src/exports/service.py, which reads it.
_SECOND_APPROVER = "export_second_approver"


def _link(invitation: Invitation) -> str:
    # In the fragment, which a browser never sends: no server log can hold it.
    return f"{get_settings().app_base_url.rstrip('/')}/activate#{invitation.token}"


def _phone(raw: str) -> str:
    try:
        parsed = phonenumbers.parse(raw, "CO")
    except phonenumbers.NumberParseException:
        parsed = None
    if parsed is None or not phonenumbers.is_valid_number(parsed):
        raise AccountError(f"{raw!r} is not a valid Colombian phone number.")
    return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)


async def create_clinic(
    session: AsyncSession, args: argparse.Namespace, now: datetime
) -> Invitation:
    """A clinic that can receive an import and send a message: one site, the usual kinds
    of appointment, and the phone every message has to give (required, so nobody finds out from
    a refused reminder that it was missing)."""
    clinic = Clinic(name=args.name.strip(), settings={_PHONE_SETTING: _phone(args.phone)})
    session.add(clinic)
    await session.flush()
    await apply_clinic_scope(session, ClinicScope(clinic_id=clinic.id))
    session.add_all(
        [
            Location(clinic_id=clinic.id, name=args.site, address=args.address.strip()),
            AppointmentType(
                clinic_id=clinic.id, name=args.appointment_type, duration_minutes=args.minutes
            ),
            *(
                AppointmentType(clinic_id=clinic.id, name=name, duration_minutes=minutes)
                for name, minutes in COMMON_APPOINTMENT_TYPES
                if name.lower() != args.appointment_type.lower()
            ),
        ]
    )
    await session.flush()
    await record_access(
        session, AccessAction.CREATE, Access(resource="clinics", resource_id=str(clinic.id))
    )
    print(f"Clinic {clinic.name}: {clinic.id}")
    return await _invite(session, clinic.id, args.admin_name, args.admin_email, now)


async def add_appointment_type(
    session: AsyncSession, args: argparse.Namespace, now: datetime
) -> None:
    """Another kind of appointment for a clinic, until it has a screen of its own for this."""
    if await session.get(Clinic, args.clinic) is None:
        raise AccountError(f"No clinic {args.clinic}.")
    if args.minutes not in DURATIONS:
        raise AccountError("The length is 10 to 60 minutes, in steps of 5.")
    await apply_clinic_scope(session, ClinicScope(clinic_id=args.clinic))
    name = " ".join(args.name.split())
    if not name:
        raise AccountError("The appointment type needs a name.")
    if await session.scalar(
        select(AppointmentType.id).where(
            AppointmentType.clinic_id == args.clinic,
            func.lower(AppointmentType.name) == name.lower(),
        )
    ):
        raise AccountError(f"This clinic already has {name!r}.")
    session.add(AppointmentType(clinic_id=args.clinic, name=name, duration_minutes=args.minutes))
    await session.flush()
    print(f"{name}: {args.minutes} minutes")


async def add_protocol(session: AsyncSession, args: argparse.Namespace, now: datetime) -> None:
    """A clinic's confirmation protocol for the knowledge base (M10), until the admin dashboard
    (M11) has a screen for it. The content is the clinic's own wording, added to its
    confirmations; a clinic edits its own there once the screen exists."""
    if await session.get(Clinic, args.clinic) is None:
        raise AccountError(f"No clinic {args.clinic}.")
    content = " ".join(args.content.split())
    if not content:
        raise AccountError("The protocol needs content.")
    if len(content) > MAX_PROTOCOL_CHARS:
        raise AccountError(f"The content is at most {MAX_PROTOCOL_CHARS} characters.")
    # Refused here rather than stored and silently dropped at send time: medical advice or a
    # clinical-preparation instruction never reaches a patient (rule 5), and the operator should
    # learn that now, not wonder later why the protocol never shows.
    refused = check_clinic_text(content)
    if refused:
        labels = ", ".join(dict.fromkeys(finding.detail for finding in refused))
        raise AccountError(
            f"That content would be dropped as {labels}: a protocol may not give medical advice "
            "or a clinical-preparation instruction."
        )
    await apply_clinic_scope(session, ClinicScope(clinic_id=args.clinic))
    title = " ".join(args.title.split()) if args.title else "Nota de confirmación"
    protocol = await knowledge.set_protocol(
        session,
        clinic_id=args.clinic,
        topic=ProtocolTopic.CONFIRMATION,
        title=title,
        content=content,
    )
    print(f"{ProtocolTopic.CONFIRMATION.value} protocol {protocol.id}: {content}")


async def _invite(
    session: AsyncSession, clinic_id: uuid.UUID, name: str, email: str, now: datetime
) -> Invitation:
    return await accounts.invite(
        session,
        clinic_id=clinic_id,
        full_name=name,
        email=email,
        role=UserRole.CLINIC_ADMIN,
        created_by=None,
        now=now,
    )


async def invite(session: AsyncSession, args: argparse.Namespace, now: datetime) -> Invitation:
    """An administrator for a clinic that has none who can sign in."""
    if await session.get(Clinic, args.clinic) is None:
        raise AccountError("There is no clinic with that id.")
    await apply_clinic_scope(session, ClinicScope(clinic_id=args.clinic))
    if await accounts.active_admins(session, clinic_id=args.clinic):
        raise AccountError(
            "That clinic has an administrator, who creates its accounts in the dashboard. "
            "If they lost access, use restore-access."
        )
    return await _invite(session, args.clinic, args.name, args.email, now)


async def restore_access(
    session: AsyncSession, args: argparse.Namespace, now: datetime
) -> Invitation:
    """A new link for an administrator. Who checked their identity, and how, is recorded."""
    index = blind_index(args.email)
    clinic_id = await session.scalar(select(func.app.clinic_of_user_email(index)))
    if clinic_id is None:
        raise AccountError("No account has that e-mail.")
    await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
    user = await session.scalar(
        select(User).where(User.email_bidx == index).with_for_update(key_share=True)
    )
    if user is None or user.role is not UserRole.CLINIC_ADMIN or user.disabled_at is not None:
        raise AccountError(
            "That account is not an active administrator. The clinic's administrator resets "
            "staff accounts, and enables a closed one, in the dashboard."
        )
    invitation = await accounts.restart_account(session, user, now=now)
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(
            resource="users",
            resource_id=str(user.id),
            detail={"event": "access_restored", "verified_by": args.verified_by},
        ),
    )
    return invitation


async def connect_whatsapp(session: AsyncSession, args: argparse.Namespace, now: datetime) -> None:
    """Say which Meta number is this clinic's: the one its patients write to, and the one its
    reminders leave from. A number that named two clinics would answer one's patients with the
    other's diary, so it is refused."""
    await apply_clinic_scope(session, ClinicScope(clinic_id=args.clinic))
    clinic = await session.get(Clinic, args.clinic, with_for_update={"key_share": True})
    if clinic is None:
        raise AccountError("There is no clinic with that id.")
    if not args.number_id.isdigit():
        raise AccountError("Give Meta's phone number ID, which is only digits, not the number.")
    owner = await session.scalar(
        select(Clinic.name).where(
            Clinic.settings[NUMBER_SETTING].astext == args.number_id, Clinic.id != clinic.id
        )
    )
    if owner is not None:
        raise AccountError(f"That number is already connected to {owner}.")
    clinic.settings = {**clinic.settings, NUMBER_SETTING: args.number_id}
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(
            resource="clinic_settings",
            resource_id=str(clinic.id),
            detail={"changed": NUMBER_SETTING},
        ),
    )
    print(f"{clinic.name} now sends and receives with that number.")


async def drop_second_approver(
    session: AsyncSession, args: argparse.Namespace, now: datetime
) -> None:
    """Exports of complete data stop waiting for a second administrator. Not in the dashboard,
    where the one who wants to export could do it alone."""
    await apply_clinic_scope(session, ClinicScope(clinic_id=args.clinic))
    clinic = await session.get(Clinic, args.clinic, with_for_update={"key_share": True})
    if clinic is None:
        raise AccountError("There is no clinic with that id.")
    clinic.settings = {**clinic.settings, _SECOND_APPROVER: False}
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(
            resource="clinic_settings",
            resource_id=str(clinic.id),
            detail={"changed": _SECOND_APPROVER, "verified_by": args.verified_by},
        ),
    )
    print(f"{clinic.name} no longer asks for a second approval.")


async def list_clinics(session: AsyncSession) -> None:
    for clinic in await session.scalars(select(Clinic).order_by(Clinic.name)):
        print(f"{clinic.id}  {clinic.name}")


async def first_link(session: AsyncSession, now: datetime) -> str | None:
    """A link for the demo clinic's administrator, until somebody has used one.

    For `main.py` on a developer's machine, where the console is private. A new link each
    time, because the last one was shown once and is not kept.
    """
    clinic_id = await session.scalar(select(Clinic.id).order_by(Clinic.created_at).limit(1))
    if clinic_id is None:
        return None
    await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
    users = await accounts.list_users(session, clinic_id=clinic_id)
    if any(user.password_hash for user in users):
        return None
    if users:
        return _link(await accounts.restart_account(session, users[0], now=now))
    return _link(
        await _invite(session, clinic_id, "Administración Demo", "admin@clinica.example", now)
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.accounts.manage", description="Clinics and their first accounts."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create-clinic", help="a new clinic and its administrator")
    create.add_argument("--name", required=True)
    create.add_argument("--phone", required=True, help="the number patients are told to call")
    create.add_argument("--address", required=True)
    create.add_argument("--site", default="Sede Principal")
    create.add_argument("--appointment-type", default="Consulta general")
    create.add_argument("--minutes", type=int, default=20)
    create.add_argument("--admin-name", required=True)
    create.add_argument("--admin-email", required=True)

    commands.add_parser("clinics", help="every clinic and its id")

    number = commands.add_parser("connect-whatsapp", help="the Meta number a clinic uses")
    number.add_argument("--clinic", type=uuid.UUID, required=True)
    number.add_argument("--number-id", required=True, help="Meta's phone number ID")

    first = commands.add_parser("invite", help="an administrator for a clinic without one")
    first.add_argument("--clinic", type=uuid.UUID, required=True)
    first.add_argument("--name", required=True)
    first.add_argument("--email", required=True)

    kind = commands.add_parser("add-appointment-type", help="another kind of appointment")
    kind.add_argument("--clinic", type=uuid.UUID, required=True)
    kind.add_argument("--name", required=True)
    kind.add_argument("--minutes", type=int, default=20, help="its usual length, 10 to 60")

    protocol = commands.add_parser(
        "add-protocol", help="a clinic's confirmation note in the knowledge base (M10)"
    )
    protocol.add_argument("--clinic", type=uuid.UUID, required=True)
    protocol.add_argument("--content", required=True, help="the clinic's own wording, verbatim")
    protocol.add_argument("--title", default="", help="a short label for staff")

    restore = commands.add_parser("restore-access", help="an administrator who lost access")
    restore.add_argument("--email", required=True)
    restore.add_argument(
        "--verified-by", required=True, help="who checked the person's identity, and how"
    )

    alone = commands.add_parser(
        "drop-second-approver", help="exports of a clinic stop needing a second administrator"
    )
    alone.add_argument("--clinic", type=uuid.UUID, required=True)
    alone.add_argument("--verified-by", required=True, help="who agreed to it, and how")
    return parser


async def _run(args: argparse.Namespace) -> None:
    context = AuditContext(
        actor_kind=ActorKind.SYSTEM, actor_id="operator", purpose="account_administration"
    )
    actions: dict[str, Callable[..., Awaitable[Invitation | None]]] = {
        "create-clinic": create_clinic,
        "add-appointment-type": add_appointment_type,
        "add-protocol": add_protocol,
        "connect-whatsapp": connect_whatsapp,
        "invite": invite,
        "restore-access": restore_access,
        "drop-second-approver": drop_second_approver,
    }
    try:
        with audit_context(context):
            async with get_sessionmaker()() as session, session.begin():
                if args.command == "clinics":
                    await list_clinics(session)
                    return
                invitation = await actions[args.command](session, args, datetime.now(UTC))
        if invitation is None:
            return
        # After the commit: a link printed for an account that was not saved opens nothing.
        until = invitation.expires_at.astimezone(BOGOTA)
        print(f"Activation link, valid until {until:%d/%m/%Y %H:%M} (Colombia), for one use:")
        print(_link(invitation))
    finally:
        await dispose_engine()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(get_settings().log_level)
    configure_event_loop_policy()
    try:
        asyncio.run(_run(args))
    except AccountError as error:
        print(error.detail_es, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through `main`
    raise SystemExit(main())
