"""Public RAG pipeline contract, using the existing agents and security layers."""

import asyncio

from app.agents.prompts import (
    rag_critic_agent,
    rag_critic_prompt,
    rag_generator_agent,
    rag_generator_prompt,
)
from app.core.db import connection
from app.guardrails import guard_context
from app.guardrails.pii import mask_pii
from app.llm.client import run_agent
from app.rag.context import build_context, context_chunk_ids
from app.repositories.chunks import get_chunks_by_ids, search_hybrid
from app.repositories.fragments import get_existing_fragment_ids
from app.schemas import CritiqueReport
from app.services.json_utils import parse_llm_json
from app.services.output_guard import check_card
from app.services.structured import confidence_gate, generate_with_healing


class SourceValidationError(Exception):
    """The model repeatedly returned invalid source references."""


def _retrieve(query, doc_ids):
    with connection() as conn:
        rows = search_hybrid(conn, query, doc_ids=doc_ids)
        details = get_chunks_by_ids(conn, [str(row['chunk_id']) for row in rows])
    return [
        {**row, **details[str(row['chunk_id'])], 'id': str(row['chunk_id']),
         **{key: row['metadata'].get(key) for key in ('page', 'section', 'brand')},
         'article': row['metadata'].get('articul')}
        for row in rows if str(row['chunk_id']) in details
    ]


async def retrieve_context_async(query: str, doc_ids: list[str] | None = None):
    query, _ = mask_pii(query)
    rows = await asyncio.to_thread(_retrieve, query, doc_ids)
    safe, report = await guard_context(rows)
    for row in safe:
        row['metadata'] = {key: row.get(key) for key in ('page', 'section')}
    context = build_context(safe)
    report.context_chunks = len(context_chunk_ids(context))
    if report.needs_review or (rows and not context):
        report.blocked = True
        report.block_reason = 'Нет безопасного контекста или превышен порог риска'
    return context, report.to_dict()


def _existing(ids):
    with connection() as conn:
        return get_existing_fragment_ids(conn, sorted(ids))


async def _source_errors(sources, allowed):
    if not sources:
        return ['Отсутствуют ссылки на источники']
    ids = {source.chunk_id for source in sources}
    errors = [f'Фрагмент {item} отсутствует в контексте' for item in ids - allowed]
    if errors:
        return errors
    existing = await asyncio.to_thread(_existing, ids)
    return [f'Фрагмент {item} не существует в БД' for item in ids - existing]


async def run_rag_pipeline(
    query: str, doc_ids: list[str] | None = None, max_attempts: int = 3
):
    if not 1 <= max_attempts <= 3:
        raise ValueError('max_attempts должен быть от 1 до 3')
    query, _ = mask_pii(query)
    context, security = await retrieve_context_async(query, doc_ids)
    if isinstance(security, dict) and security.get('blocked'):
        return None, 0, 'rejected', 'needs_review', security
    allowed = context_chunk_ids(context)
    if not allowed:
        raise ValueError('Не найден релевантный контекст')
    feedback = []
    source_errors = []
    critic = rag_critic_agent.clone(name='Critic')
    for attempt in range(1, max_attempts + 1):
        draft = await generate_with_healing(
            rag_generator_agent,
            rag_generator_prompt(context, query, feedback or None),
            runner=run_agent,
        )
        if isinstance(security, dict):
            draft = check_card(draft, attempt, security)
            if draft is None:
                return None, attempt, 'rejected', 'needs_review', security
        source_errors = await _source_errors(draft.sources, allowed)
        if source_errors:
            feedback = source_errors
            continue
        out = await run_agent(critic, rag_critic_prompt(context, draft, query))
        report = out if isinstance(out, CritiqueReport) else CritiqueReport.model_validate(
            parse_llm_json(out)
        )
        source_errors = (
            await _source_errors(report.sources, allowed)
            if report.sources
            else []
        )
        if source_errors:
            feedback = report.issues + source_errors
            continue
        if report.verdict == 'approve':
            return draft, attempt, 'approved', confidence_gate(draft), security
        feedback = report.issues
    if source_errors:
        raise SourceValidationError('; '.join(source_errors))
    return draft, max_attempts, 'rejected', 'needs_review', security
