"""Temporal-activities: те же стадии пайплайна из app/services.

Activities выполняются БЕЗ песочницы — здесь можно импортировать конфиг,
LLM-клиент, ходить в сеть. Данные передаём JSON-строками: Temporal
сериализует их в историю workflow, Pydantic-валидация — на границе.
"""
import json
from dataclasses import asdict

from temporalio import activity
from temporalio.exceptions import ApplicationError

from app.core.db import connection
from app.guardrails.pii import mask_pii
from app.repositories import jobs as jobs_repo
from app.schemas import CardDraft, SourceReference, SupplierFacts
from app.services import pipeline, retrieval, validation
from app.services.documents import process_document
from app.services.indexing import index_document
from app.services.output_guard import check_card


@activity.defn
async def extract_activity(supplier_text: str) -> str:
    facts = await pipeline.extract(supplier_text)
    return facts.model_dump_json()


@activity.defn
async def generate_activity(facts_json: str, feedback_json: str | None = None) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    feedback = json.loads(feedback_json) if feedback_json else None
    draft = await pipeline.generate(facts, feedback)
    return draft.model_dump_json()


@activity.defn
async def critique_activity(facts_json: str, draft_json: str) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    draft = CardDraft.model_validate_json(draft_json)
    report = await pipeline.critique(facts, draft)
    return report.model_dump_json()

@activity.defn
def update_job_status_activity(
    job_id: str,
    status: str,
    result_json: str | None = None,
    error: str | None = None,
    attempts: int | None = None,
    guard_report: dict | None = None,
) -> None:
    result = (
        CardDraft.model_validate_json(result_json)
        if result_json is not None
        else None
    )

    jobs_repo.update_job_status(
        job_id,
        status,
        result=result,
        error=error,
        attempts=attempts,
        guard_report=guard_report,
    )

@activity.defn
def process_document_activity(
    document_id: str,
    file_path: str,
) -> int:
    return process_document(document_id, file_path)

@activity.defn
def index_document_activity(document_id: str) -> int:
    return index_document(document_id)

@activity.defn
async def retrieve_context_activity(
    document_ids: list[str],
    product_hint: str | None = None,
) -> dict:
    """Получить релевантный контекст для генерации карточки."""

    with connection() as conn:
        context = await retrieval.retrieve_context_async(
            conn,
            document_ids,
            product_hint,
        )

    if not context.fragment_ids and not (context.guard_report or {}).get("blocked"):
        raise ApplicationError(
            "Не найден релевантный контекст",
            non_retryable=True,
        )

    result = asdict(context)
    if result["guard_report"] is None:
        del result["guard_report"]
    return result

@activity.defn
async def generate_from_context_activity(
    context: str,
    product_hint: str | None = None,
    feedback: list[str] | None = None,
    attempt: int = 1,
) -> dict:
    """Сгенерировать карточку на основе контекста документов."""

    if product_hint:
        product_hint, _ = mask_pii(product_hint)
    draft = await pipeline.generate_from_context(
        context=context,
        product_hint=product_hint,
        feedback=feedback,
    )

    report: dict = {}
    safe = check_card(draft, attempt, report)
    return {"draft_json": safe.model_dump_json() if safe else None, "guard_report": report}

@activity.defn
def validate_sources_activity(
    sources: list[dict],
    context_fragment_ids: list[str],
) -> list[str]:
    """Проверить достоверность ссылок на источники."""

    source_references = [
        SourceReference.model_validate(source)
        for source in sources
    ]

    with connection() as conn:
        return validation.validate_sources(
            conn,
            source_references,
            context_fragment_ids,
        )

@activity.defn
async def critique_from_context_activity(
    context: str,
    draft_json: str,
    product_hint: str | None = None,
) -> str:
    """Оценить карточку товара с учётом исходного контекста."""

    draft = CardDraft.model_validate_json(draft_json)

    if product_hint:
        product_hint, _ = mask_pii(product_hint)
    report = await pipeline.critique_from_context(
        context=context,
        draft=draft,
        product_hint=product_hint,
    )

    return report.model_dump_json()
