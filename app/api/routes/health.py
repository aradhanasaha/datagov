"""Liveness and readiness.

They answer different questions, which is why there are two:
  /healthz  is this process running?            (no dependencies touched)
  /readyz   can it actually serve a request?    (Postgres reachable)

A container whose database is unreachable is alive but useless. Reporting it
as ready would send it traffic it cannot serve.
"""

from typing import Any

from fastapi import APIRouter, Response
from sqlalchemy import text

from app.db.session import session_scope

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(response: Response) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    ready = True

    try:
        async with session_scope() as session:
            datasets = (await session.execute(text("SELECT count(*) FROM datasets"))).scalar_one()
        checks["postgres"] = {"ok": True, "datasets": int(datasets)}
        if not datasets:
            # Reachable but empty: the catalog sync has never run, so every
            # question would return "no dataset fits".
            checks["postgres"]["warning"] = "catalog is empty; run the sync"
    except Exception as exc:
        ready = False
        checks["postgres"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    if not ready:
        response.status_code = 503
    return {"status": "ready" if ready else "not ready", "checks": checks}
