"""The dashboard's API, mounted at /review.

Everything here answers to a signed-in member of the clinic's staff, for that clinic only
(src/api/dependencies.py). What only an administrator may do is in the second group: the
reports, the audit log, the exports, the accounts and the clinic's settings.

The prefix is from the first milestone, when this was a read-only review of synthetic data.
It stays because every caller uses it.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import current_user, no_real_patients, require_admin
from src.api.review import (
    audit,
    calendar,
    cases,
    clinic_settings,
    conversation,
    data_exports,
    identity,
    live,
    messages,
    patients,
    protocols,
    reference,
    reporting,
    scheduling,
    users,
)

router = APIRouter(prefix="/review", tags=["dashboard"], dependencies=[Depends(current_user)])
for module in (
    reference,
    patients,
    identity,
    scheduling,
    calendar,
    cases,
    reporting,
    live,
    messages,
):
    router.include_router(module.router)
router.include_router(conversation.router, dependencies=[Depends(no_real_patients)])

for admin_router in (
    audit.router,
    clinic_settings.router,
    data_exports.router,
    protocols.router,
    reporting.admin_router,
    users.router,
):
    router.include_router(admin_router, dependencies=[Depends(require_admin)])

__all__ = ["router"]
