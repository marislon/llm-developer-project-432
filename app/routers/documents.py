from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from temporalio.client import Client

from app.core.config import settings
from app.core.db import connection
from app.repositories import documents as documents_repo
from app.services.documents import DocumentUploadError, store_document

router = APIRouter(prefix="/documents", tags=["documents"])

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("", status_code=202)
async def upload_document(file: UploadFile = File(...)):
    try:
        result = await run_in_threadpool(
            store_document,
            file.filename or "",
            file.file,
            UPLOAD_DIR,
        )

    except DocumentUploadError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    if result["status"] == "existing":
        return result

    document_id = result["document_id"]
    file_path = result["file_path"]

    client = await Client.connect(settings.temporal_host)

    await client.start_workflow(
        "DocumentWorkflow",
        args=[document_id, str(file_path)],
        id=f"document-{document_id}",
        task_queue=settings.temporal_task_queue,
    )

    return {
        "document_id": document_id,
        "status": "new",
    }


@router.get("/{document_id}")
def get_document_status(document_id: str):
    with connection() as conn:
        document = documents_repo.get_document(
            conn, document_id
        )

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Документ не найден",
            )

        chunks_count = documents_repo.count_fragments(
            conn, document_id
        )

    return {
        **document,
        "chunks_count": chunks_count,
    }
