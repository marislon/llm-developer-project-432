"""Синхронный вариант генерации карточки."""

from fastapi import APIRouter, HTTPException

from app.schemas.cards import CardDraft
from app.schemas.jobs import JobIn
from app.services.pipeline import run_pipeline
from app.services.structured import CardValidationError

router = APIRouter(tags=["cards"])


@router.post("/cards", response_model=CardDraft)
async def create_card(body: JobIn) -> CardDraft:
    try:
        draft, _attempts, _verdict, _status = await run_pipeline(
            body.supplier_text
        )
    except CardValidationError as exc:
        raise HTTPException(
            status_code=502,
            detail="Не удалось получить корректную карточку от LLM",
        ) from exc

    return draft
