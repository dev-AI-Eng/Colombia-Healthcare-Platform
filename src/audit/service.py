"""Recording and verifying access-log entries.

Tamper evidence
    Each entry stores
    `row_hash = HMAC-SHA256(audit_chain_key, prev_hash || canonical_json(fields))`,
    where `prev_hash` is the previous entry's `row_hash`. The hash covers every
    stored column except `id`, `prev_hash` and `row_hash` itself.

    The key makes the chain unforgeable by database access alone: rewriting the
    log end to end requires `AUDIT_CHAIN_KEY`, which outside development is held
    where the database account cannot read it.

    `verify_chain` detects an entry that was altered, and an entry deleted or
    inserted anywhere before the newest entry. Removal of the *newest* entries
    leaves a chain that is still internally consistent, so `anchor_chain`
    periodically records the tip in `audit.chain_anchor` and in the application
    log. `verify_chain` checks the newest anchor against the log and reports
    truncation when the entry it witnessed is gone or changed.

    Somebody holding both the owner account and the chain key could rewrite the
    whole log, recompute every hash and replace the anchors stored beside it. For
    that, `write_external_anchor` also leaves each anchor as a file that is never
    overwritten, in a directory the backup job copies to storage that refuses
    changes (ADR-09). `verify_chain` compares **every** file, not the newest: a
    rewritten log agrees with an anchor taken after the rewrite, and with none
    taken before it.

Concurrency
    Extending the chain requires reading its tip, so writers take a
    transaction-scoped PostgreSQL advisory lock first. The lock is released when
    the writing transaction commits or rolls back. This serializes audited
    transactions with each other; unaudited work is unaffected.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction, get_context
from src.audit.models import AccessLogEntry, ChainAnchor
from src.core.config import get_settings
from src.core.pagination import PageRequest, PageResult, fetch_page
from src.core.tenancy import CLINIC_SETTING

_log = structlog.get_logger(__name__)

# Arbitrary application-wide key for pg_advisory_xact_lock.
_CHAIN_LOCK_KEY = 0x0A0D17C4A1


@dataclass(frozen=True, slots=True)
class Access:
    """One record accessed. `patient_id` is set whenever the record is patient data."""

    resource: str
    resource_id: str | None = None
    patient_id: uuid.UUID | None = None
    processor: str | None = None
    processor_model: str | None = None
    fields_disclosed: tuple[str, ...] | None = None
    zero_retention: bool | None = None
    #: `context.DENIED` for an attempt that was refused.
    outcome: str | None = None
    #: Strings, whole numbers and booleans only: they read back from JSONB as written,
    #: which the hash depends on. A fraction would not.
    detail: Mapping[str, str | int | bool | None] | None = None


@dataclass(frozen=True, slots=True)
class ChainVerification:
    rows_checked: int
    first_broken_id: int | None
    #: Set when the newest anchor witnesses an entry the log no longer matches.
    truncated_after_id: int | None = None
    #: The oldest entry an external anchor witnessed that is gone or no longer has that
    #: hash: the log was rewritten, however consistent it looks.
    rewritten_at_id: int | None = None
    #: The newest entry an external anchor witnessed, when the log ends before it: entries
    #: were removed, or the database is a copy older than that anchor.
    ends_before_id: int | None = None
    #: How many external anchors were compared. Zero means nothing outside the database
    #: vouches for the log.
    external_anchors: int = 0

    @property
    def intact(self) -> bool:
        return (
            self.first_broken_id is None
            and self.truncated_after_id is None
            and self.rewritten_at_id is None
            and self.ends_before_id is None
        )


def _normalize_ip(value: object) -> str | None:
    """Return a valid IP address string, or None.

    The column type is `inet`. Client addresses are not always IPs (test
    clients, Unix sockets, some proxy setups), and recording one must not make
    the request fail.
    """
    if value is None:
        return None
    try:
        return str(ipaddress.ip_address(str(value)))
    except ValueError:
        return None


def _hashed_fields(entry: AccessLogEntry) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "occurred_at": entry.occurred_at.astimezone(UTC).isoformat(),
        "clinic_id": str(entry.clinic_id) if entry.clinic_id else None,
        "actor_kind": entry.actor_kind,
        "actor_id": entry.actor_id,
        "patient_id": str(entry.patient_id) if entry.patient_id else None,
        "action": entry.action,
        "resource": entry.resource,
        "resource_id": entry.resource_id,
        "purpose": entry.purpose,
        "channel": entry.channel,
        "request_id": entry.request_id,
        "ip": _normalize_ip(entry.ip),
        "processor": entry.processor,
        "processor_model": entry.processor_model,
        "fields_disclosed": list(entry.fields_disclosed) if entry.fields_disclosed else None,
        "zero_retention": entry.zero_retention,
    }
    # Only when present: entries written before migration 0020 were hashed without them.
    if entry.outcome is not None:
        fields["outcome"] = entry.outcome
    if entry.detail is not None:
        fields["detail"] = entry.detail
    return fields


def _compute_hash(entry: AccessLogEntry, prev_hash: bytes | None) -> bytes:
    canonical = json.dumps(
        _hashed_fields(entry), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    key = get_settings().audit_chain_key.get_secret_value().encode("utf-8")
    return hmac.new(key, (prev_hash or b"") + canonical.encode("utf-8"), "sha256").digest()


async def record_accesses(
    session: AsyncSession, action: AccessAction, accesses: Sequence[Access]
) -> None:
    """Append one entry per access, attributed to the bound `AuditContext`.

    Entries are flushed into the caller's transaction and become durable only
    when that transaction commits, together with the work being audited.

    The clinic is the context's, or the one bound to the transaction when the
    context names none (a worker sweeping clinics, the webhook): an entry with no
    clinic is one its administrator can never see.
    """
    if not accesses:
        return
    context = get_context()

    _, bound = (
        await session.execute(
            select(
                func.pg_advisory_xact_lock(_CHAIN_LOCK_KEY),
                func.current_setting(CLINIC_SETTING, True),
            )
        )
    ).one()
    clinic_id = context.clinic_id or (uuid.UUID(bound) if bound else None)
    prev_hash = await session.scalar(
        select(AccessLogEntry.row_hash).order_by(AccessLogEntry.id.desc()).limit(1)
    )
    occurred_at = datetime.now(UTC)

    for access in accesses:
        entry = AccessLogEntry(
            occurred_at=occurred_at,
            clinic_id=clinic_id,
            actor_kind=context.actor_kind.value,
            actor_id=context.actor_id,
            patient_id=access.patient_id,
            action=action.value,
            resource=access.resource,
            resource_id=access.resource_id,
            purpose=context.purpose,
            channel=context.channel,
            request_id=context.request_id,
            ip=_normalize_ip(context.ip),
            processor=access.processor,
            processor_model=access.processor_model,
            fields_disclosed=list(access.fields_disclosed) if access.fields_disclosed else None,
            zero_retention=access.zero_retention,
            outcome=access.outcome,
            detail=dict(access.detail) if access.detail else None,
            prev_hash=prev_hash,
        )
        entry.row_hash = _compute_hash(entry, prev_hash)
        session.add(entry)
        # Flush each entry on its own so ids are assigned in chain order;
        # verification walks the chain in id order.
        await session.flush()
        prev_hash = entry.row_hash


async def record_access(session: AsyncSession, action: AccessAction, access: Access) -> None:
    await record_accesses(session, action, [access])


async def anchor_chain(session: AsyncSession) -> ChainAnchor:
    """Witness the current tip of the chain, in the database and in the log.

    Call this on a schedule; every anchor bounds how many of the newest entries
    could be removed without the loss showing up in `verify_chain`.

    Takes the same lock as `record_accesses`, so the tip cannot move while it is
    being read. The anchor becomes durable when the caller's transaction commits.
    """
    await session.execute(select(func.pg_advisory_xact_lock(_CHAIN_LOCK_KEY)))
    tip = (
        await session.execute(
            select(AccessLogEntry.id, AccessLogEntry.row_hash)
            .order_by(AccessLogEntry.id.desc())
            .limit(1)
        )
    ).one_or_none()
    count = await session.scalar(select(func.count()).select_from(AccessLogEntry)) or 0

    anchor = ChainAnchor(
        anchored_at=datetime.now(UTC),
        entry_id=tip.id if tip else None,
        row_hash=tip.row_hash if tip else None,
        entry_count=count,
    )
    session.add(anchor)
    await session.flush()
    _log.info(
        "audit.chain_anchored",
        anchor_id=anchor.id,
        entry_id=anchor.entry_id,
        entry_count=anchor.entry_count,
        row_hash=anchor.row_hash.hex() if anchor.row_hash else None,
    )
    return anchor


def write_external_anchor(anchor: ChainAnchor, directory: Path) -> Path | None:
    """Leave the anchor as a file of its own, or None when there is nothing to witness.

    Written under another name and then linked, so it is there whole or not at all, and an
    existing file is an error and never replaced. What
    keeps it from being changed later is where the backup job copies it: a bucket whose
    retention lock refuses to delete or overwrite (deploy/RUNBOOK.md).
    """
    if anchor.entry_id is None or anchor.row_hash is None:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"anchor-{anchor.entry_id:012d}-{anchor.id:012d}.json"
    content = {
        "anchored_at": anchor.anchored_at.astimezone(UTC).isoformat(),
        "entry_id": anchor.entry_id,
        "row_hash": anchor.row_hash.hex(),
        "entry_count": anchor.entry_count,
    }
    unfinished = directory / f".{path.name}.new"
    try:
        unfinished.write_text(json.dumps(content), encoding="utf-8")
        path.hardlink_to(unfinished)
    finally:
        unfinished.unlink(missing_ok=True)
    return path


def _external_anchors(directory: Path) -> dict[int, str]:
    """Every anchor file, as entry id to hash. A file that cannot be read is a ValueError: an
    anchor somebody damaged must not pass for one that was never taken."""
    anchors: dict[int, str] = {}
    for path in sorted(directory.glob("anchor-*.json")):
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
            entry_id, row_hash = int(content["entry_id"]), str(content["row_hash"])
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"the external anchor {path.name} is damaged") from error
        if anchors.setdefault(entry_id, row_hash) != row_hash:
            raise ValueError(f"two external anchors disagree about entry {entry_id}")
    return anchors


async def _rewritten_at(session: AsyncSession, anchors: Mapping[int, str]) -> int | None:
    found: dict[int, str] = {}
    ids = sorted(anchors)
    for first in range(0, len(ids), 1000):
        rows = await session.execute(
            select(AccessLogEntry.id, AccessLogEntry.row_hash).where(
                AccessLogEntry.id.in_(ids[first : first + 1000])
            )
        )
        found.update((entry_id, row_hash.hex()) for entry_id, row_hash in rows)
    return next((entry_id for entry_id in ids if found.get(entry_id) != anchors[entry_id]), None)


async def _truncation_after(session: AsyncSession) -> int | None:
    """The id the newest anchor witnessed, if the log no longer matches it."""
    anchor = await session.scalar(select(ChainAnchor).order_by(ChainAnchor.id.desc()).limit(1))
    if anchor is None or anchor.entry_id is None:
        return None
    row_hash = await session.scalar(
        select(AccessLogEntry.row_hash).where(AccessLogEntry.id == anchor.entry_id)
    )
    return anchor.entry_id if row_hash != anchor.row_hash else None


async def verify_chain(
    session: AsyncSession, batch_size: int = 1000, anchor_dir: Path | None = None
) -> ChainVerification:
    """Recompute every hash in id order, streaming rows in batches.

    Also compares the newest anchor with the log, which is what makes removal of
    the newest entries visible, and every external anchor, which is what makes a
    complete rewrite visible. `anchor_dir` is where to read those from; left out,
    it is the configured directory. An auditor passes a copy downloaded from the
    locked bucket, which nobody with access to the server could have touched.
    """
    configured = get_settings().audit_anchor_dir
    directory = anchor_dir or (Path(configured) if configured else None)
    anchors = _external_anchors(directory) if directory is not None else {}
    checked = 0
    last_id = 0
    prev_hash: bytes | None = None
    result = await session.stream_scalars(
        select(AccessLogEntry).order_by(AccessLogEntry.id).execution_options(yield_per=batch_size)
    )
    async for entry in result:
        checked += 1
        if entry.prev_hash != prev_hash or entry.row_hash != _compute_hash(entry, prev_hash):
            await result.close()
            return ChainVerification(
                rows_checked=checked, first_broken_id=entry.id, external_anchors=len(anchors)
            )
        prev_hash, last_id = entry.row_hash, entry.id
    newest = max(anchors, default=0)
    within = {entry_id: row_hash for entry_id, row_hash in anchors.items() if entry_id <= last_id}
    return ChainVerification(
        rows_checked=checked,
        first_broken_id=None,
        truncated_after_id=await _truncation_after(session),
        rewritten_at_id=await _rewritten_at(session, within),
        ends_before_id=newest if newest > last_id else None,
        external_anchors=len(anchors),
    )


@dataclass(frozen=True, slots=True)
class EntryFilter:
    """Which entries to read. The screen and its download share it, so they cannot differ."""

    clinic_id: uuid.UUID | None = None
    patient_id: uuid.UUID | None = None
    action: str | None = None
    resource: str | None = None
    actor_kind: str | None = None
    actor_id: str | None = None
    occurred_from: datetime | None = None
    occurred_before: datetime | None = None


def _matching(filters: EntryFilter) -> Select[tuple[AccessLogEntry]]:
    """Newest entries first."""
    statement = select(AccessLogEntry).order_by(AccessLogEntry.id.desc())
    for column, value in (
        (AccessLogEntry.clinic_id, filters.clinic_id),
        (AccessLogEntry.patient_id, filters.patient_id),
        (AccessLogEntry.action, filters.action),
        (AccessLogEntry.resource, filters.resource),
        (AccessLogEntry.actor_kind, filters.actor_kind),
        (AccessLogEntry.actor_id, filters.actor_id),
    ):
        if value is not None:
            statement = statement.where(column == value)
    if filters.occurred_from is not None:
        statement = statement.where(AccessLogEntry.occurred_at >= filters.occurred_from)
    if filters.occurred_before is not None:
        statement = statement.where(AccessLogEntry.occurred_at < filters.occurred_before)
    return statement


async def list_entries(
    session: AsyncSession, *, page: PageRequest, filters: EntryFilter
) -> PageResult[AccessLogEntry]:
    """Newest entries first. The read itself is recorded as an access."""
    rows, total = await fetch_page(session, _matching(filters), page)
    entries = [row[0] for row in rows]
    await record_access(
        session, AccessAction.READ, Access(resource="audit_log", patient_id=filters.patient_id)
    )
    return PageResult(items=entries, total=total, limit=page.limit, offset=page.offset)


@dataclass(frozen=True, slots=True)
class Extent:
    """How much there is to download, and the state of the whole chain at that moment."""

    total: int
    head_id: int
    head_hash: bytes


async def extent(session: AsyncSession, filters: EntryFilter) -> Extent:
    """Taken once and passed to `entries_up_to`, so what is written about a download and what
    is in it are one moment of a log that never stops growing."""
    head_id, head_hash = (
        await session.execute(
            select(AccessLogEntry.id, AccessLogEntry.row_hash)
            .order_by(AccessLogEntry.id.desc())
            .limit(1)
        )
    ).one()
    counted = _matching(filters).where(AccessLogEntry.id <= head_id).order_by(None).subquery()
    total = await session.scalar(select(func.count()).select_from(counted))
    return Extent(total=total or 0, head_id=head_id, head_hash=head_hash)


async def entries_up_to(
    session: AsyncSession, filters: EntryFilter, *, head_id: int
) -> AsyncIterator[Sequence[AccessLogEntry]]:
    """What `list_entries` pages through, all of it, a thousand at a time. The caller records
    the download."""
    statement = _matching(filters).where(AccessLogEntry.id <= head_id)
    found = await session.stream_scalars(statement.execution_options(yield_per=1000))
    async for entries in found.partitions():
        yield entries
