"""WhatsApp's 24-hour customer-service window (ADR-06).

Free-form text may be sent only within 24 hours of the patient's last message;
outside it, only a pre-approved template. The check is a pure function of two
timestamps so the rule can be tested at its boundary without a database.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

WINDOW: Final = dt.timedelta(hours=24)


def window_open(last_inbound_at: dt.datetime | None, now: dt.datetime) -> bool:
    """Whether free text may be sent now.

    No inbound message at all means the window was never opened: the patient has
    not written, so only a template is allowed. The boundary is exclusive: at
    exactly 24 hours the window is closed, because a send that races the edge
    would otherwise be refused by the provider after we had called it allowed.
    """
    if last_inbound_at is None:
        return False
    if last_inbound_at.tzinfo is None or now.tzinfo is None:
        raise ValueError("both times must be timezone-aware")
    return dt.timedelta(0) <= now - last_inbound_at < WINDOW
