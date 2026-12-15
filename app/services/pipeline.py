"""Управление пайплайном генерации карточки товара."""

import asyncio
import json

import psycopg
from pydantic import ValidationError

from app.agents.prompts import (
    critic_agent,
    critic_prompt,
    extractor_agent,
    extractor_prompt,
    field_repair_prompt,
    generator_agent,
    generator_prompt,
    healing_prompt,
    judge_agent,
    judge_prompt,
    rag_critic_agent,
    rag_critic_prompt,
    rag_generator_agent,
    rag_generator_prompt,
)
from app.core.config import settings
from app.core.logging import get_logger
from app.guardrails.pii import mask_pii
from app.llm.client import run_agent
from app.schemas import CardDraft, CritiqueReport, JudgeReport, SupplierFacts
from app.services.output_guard import check_card
from app.services.retrieval import retrieve_context_async
from app.services.validation import (
    get_invalid_fields,
    preserve_valid_fields,
    remove_duplicate_missing_fields,
    validate_sources,
)

log = get_logger(__name__)

async def extract(supplier_text: str) -> SupplierFacts:
    log.info("step_extract_start")

    out = await run_agent(
        extractor_agent,
        extractor_prompt(supplier_text),
    )

    if isinstance(out, SupplierFacts):
        facts = out
    else:
        facts = SupplierFacts.model_validate_json(_ensure_json(out))

    facts.missing_fields = remove_duplicate_missing_fields(
        facts.characteristics,
        facts.missing_fields,
    )

    return facts


async def generate(
    facts: SupplierFacts,
    feedback: list[str] | None = None,
) -> CardDraft:
    log.info("step_generate_start")

    original_prompt = generator_prompt(facts, feedback)

    return await _generate_with_healing(
        generator_agent,
        original_prompt,
    )


async def _generate_with_healing(
        agent,
        original_prompt: str,
) -> CardDraft:
    """Генерация карточки с исправлением ошибок валидации."""

    out = await run_agent(
        agent,
        original_prompt,
    )

    invalid_response = str(out)
    max_healing_attempts = 2
    original_data = None
    invalid_fields = set()
    field_repair_attempted = False
    field_repair_pending = False
    for attempt in range(max_healing_attempts + 1):
        try:
            current_data = json.loads(_ensure_json(invalid_response))
            if field_repair_pending:
                field_name = next(iter(invalid_fields))

                if (
                    not isinstance(current_data, dict)
                    or set(current_data) != {field_name}
                ):
                    raise ValueError(
                        f"Ожидался JSON только с полем {field_name}"
                    )

                current_data = {
                    **original_data,
                    field_name: current_data[field_name],
                }
                field_repair_pending = False
            if original_data is not None:
                current_data = preserve_valid_fields(
                    original=original_data,
                    corrected=current_data,
                    invalid_fields=invalid_fields,
                )

            return CardDraft.model_validate(current_data)

        except (ValidationError, ValueError) as exc:
            log.warning(
                "card_validation_failed",
                attempt=attempt + 1,
                error_type=type(exc).__name__,
            )
            if isinstance(exc, ValidationError) and original_data is None:
                original_data = json.loads(_ensure_json(invalid_response))
                invalid_fields = get_invalid_fields(exc)
            if attempt == max_healing_attempts:
                raise

            if (
                original_data is not None
                and len(invalid_fields) == 1
                and not field_repair_attempted
            ):
                field_name = next(iter(invalid_fields))

                repair_request = field_repair_prompt(
                    draft=original_data,
                    field_name=field_name,
                    validation_error=str(exc),
                    original_prompt=original_prompt,
                )
                field_repair_attempted = True
                field_repair_pending = True
            else:
                repair_request = healing_prompt(
                    original_prompt=original_prompt,
                    invalid_response=invalid_response,
                    validation_error=str(exc),
                )

            repair_agent = agent.clone(
                model=settings.llm_cheap_model,
            )

            invalid_response = str(
                await run_agent(repair_agent, repair_request)
            )

async def generate_from_context(
    context: str,
    product_hint: str | None = None,
    feedback: list[str] | None = None,
) -> CardDraft:
    """Генерация карточки на основе контекста документов."""

    log.info("step_rag_generate_start")

    original_prompt = rag_generator_prompt(
        context=context,
        product_hint=product_hint,
        feedback=feedback,
    )

    log.info(
        "rag_prompt_size",
        context_chars=len(context),
        prompt_chars=len(original_prompt),
    )

    return await _generate_with_healing(
        rag_generator_agent,
        original_prompt,
    )

async def critique(
    facts: SupplierFacts,
    draft: CardDraft,
) -> CritiqueReport:
    log.info("step_critique_start")

    out = await run_agent(
        critic_agent,
        critic_prompt(facts, draft),
    )

    if isinstance(out, CritiqueReport):
        return out

    return CritiqueReport.model_validate_json(
        _ensure_json(out)
    )
async def critique_from_context(
    context: str,
    draft: CardDraft,
    product_hint: str | None = None,
) -> CritiqueReport:
    """Проверка карточки на основе контекста документов."""

    log.info("step_rag_critique_start")

    out = await run_agent(
        rag_critic_agent,
        rag_critic_prompt(
            context=context,
            draft=draft,
            product_hint=product_hint,
        ),
    )

    if isinstance(out, CritiqueReport):
        return out

    return CritiqueReport.model_validate_json(
        _ensure_json(out)
    )

async def judge_from_context(
    context: str,
    draft: CardDraft,
    product_hint: str | None = None,
) -> JudgeReport:
    """Оценка фактической обоснованности карточки."""

    log.info("step_judge_start")

    out = await run_agent(
        judge_agent,
        judge_prompt(
            context=context,
            draft=draft,
            product_hint=product_hint,
        ),
    )

    if isinstance(out, JudgeReport):
        return out

    return JudgeReport.model_validate_json(
        _ensure_json(out)
    )

def _ensure_json(text) -> str:
    """Извлечь JSON-объект из ответа LLM."""
    s = str(text).strip()

    start = s.find("{")
    if start == -1:
        raise ValueError("В ответе LLM не найден JSON-объект")

    decoder = json.JSONDecoder()
    obj, _end = decoder.raw_decode(s[start:])

    return json.dumps(obj, ensure_ascii=False)

async def run_pipeline(supplier_text: str, max_attempts: int = 3):
    """Полный цикл: extract → generate → critique → итог."""

    if not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts должен быть от 1 до 3")

    feedback: list[str] = []

    for attempt in range(1, max_attempts + 1):
        facts = await extract(supplier_text)
        draft = await generate(facts, feedback or None)
        report = await critique(facts, draft)

        if report.verdict == "approve":
            log.info("pipeline_approved", attempts=attempt)
            return draft, attempt, "approved", "done"

        feedback = report.issues

        log.info(
            "pipeline_regenerate",
            attempt=attempt,
            issues=feedback,
        )

    return draft, max_attempts, "rejected", "rejected"

async def run_rag_pipeline_with_context(
    conn: psycopg.Connection,
    document_ids: list[str],
    product_hint: str | None = None,
    max_attempts: int = 3,
    guard_report: dict | None = None,
):
    """Генерация карточки на основе документов поставщика."""

    context = await retrieve_context_async(
        conn,
        document_ids,
        product_hint,
    )

    security = context.guard_report or {}
    if guard_report is not None:
        guard_report.update(security)
        security = guard_report
    if security.get("blocked"):
        return None, 0, "waiting_for_human", context.text
    if product_hint:
        product_hint, _ = mask_pii(product_hint)
    if not context.fragment_ids:
        raise ValueError("Не найден релевантный контекст")

    feedback: list[str] = []

    for attempt in range(1, max_attempts + 1):
        draft = await generate_from_context(
            context=context.text,
            product_hint=product_hint,
            feedback=feedback or None,
        )
        if context.guard_report is not None:
            draft = check_card(draft, attempt, security)
            if draft is None:
                return None, attempt, "waiting_for_human", context.text
        source_errors = await asyncio.to_thread(
            validate_sources,
            conn,
            draft.sources,
            context.fragment_ids,
        )

        if source_errors:
            feedback = source_errors

            log.info(
                "rag_generator_invalid_sources",
                attempt=attempt,
                issues=feedback,
            )

            continue

        report = await critique_from_context(
            context=context.text,
            draft=draft,
            product_hint=product_hint,
        )

        source_errors = await asyncio.to_thread(
            validate_sources,
            conn,
            report.sources,
            context.fragment_ids,
        )

        if source_errors:
            feedback = report.issues + source_errors

            log.info(
                "rag_critic_invalid_sources",
                attempt=attempt,
                issues=feedback,
            )

            continue

        if report.verdict == "approve":
            log.info("rag_pipeline_approved", attempts=attempt)
            return draft, attempt, "approved", context.text

        feedback = report.issues

        log.info(
            "rag_pipeline_regenerate",
            attempt=attempt,
            issues=feedback,
        )

    return draft, max_attempts, "rejected", context.text

async def run_rag_pipeline(
    conn: psycopg.Connection,
    document_ids: list[str],
    product_hint: str | None = None,
    max_attempts: int = 3,
    guard_report: dict | None = None,
):
    """Генерация карточки с сохранением существующего интерфейса."""

    draft, attempts, status, _context = (
        await run_rag_pipeline_with_context(
            conn=conn,
            document_ids=document_ids,
            product_hint=product_hint,
            max_attempts=max_attempts,
            guard_report=guard_report,
        )
    )

    return draft, attempts, status
