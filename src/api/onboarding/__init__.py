"""Spreadsheet onboarding API, mounted at /onboarding. For the clinic's administrator.

An import writes doctors, patients and appointments for the whole clinic, and its staging
rows show the file's own document numbers and phones, so it is not a reception task.

`review` is the plain HTML version of the import screens, for driving an import without the
dashboard. It exists in synthetic-data mode only.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import require_admin, synthetic_only
from src.api.onboarding import review, routes

router = APIRouter(prefix="/onboarding", tags=["onboarding"], dependencies=[Depends(require_admin)])
router.include_router(routes.router)
router.include_router(review.router, dependencies=[Depends(synthetic_only)])

__all__ = ["router"]
