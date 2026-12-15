"""Асинхронная генерация карточки через Temporal."""

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.repositories import jobs as jobs_repo
from app.schemas.jobs import JobIn
from app.temporal.client import get_temporal_client

router = APIRouter(tags=["jobs"])


@router.post("/jobs", status_code=202)
async def create_job(
    body: JobIn,
    idempotency_key: str | None = Header(
        default=None,
        alias="Idempotency-Key",
    ),
):
    try:
        job_id, created = jobs_repo.create_job_with_connection(
            {"supplier_text": body.supplier_text},
            idempotency_key,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    if created:
        client = await get_temporal_client()

        await client.start_workflow(
            "CardWorkflow",
            args=[
                body.supplier_text,
                3,
                job_id,
                settings.confidence_threshold,
            ],
            id=job_id,
            task_queue=settings.temporal_task_queue,
        )

    return JSONResponse(
        {"id": job_id, "status": "pending"},
        status_code=202,
    )


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs_repo.get_job_by_id(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Задание не найдено",
        )

    return job
