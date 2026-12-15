from fastapi import APIRouter, HTTPException

from app.core.db import connection

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/ready")
def ready():
    try:
        with connection() as conn:
            conn.execute("SELECT 1")

            row = conn.execute(
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()

            if row is None:
                raise RuntimeError("Extension vector is not installed")

        return {"status": "ready", "vector": "active"}

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Database is not ready"
        ) from exc
