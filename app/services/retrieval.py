"""Получение релевантного контекста для RAG-пайплайна."""
import asyncio
import re
from pathlib import Path

import psycopg

from app.guardrails import guard_context
from app.guardrails.pii import mask_pii
from app.repositories.documents import get_document
from app.repositories.fragments import SearchFilters, search_hybrid
from app.services.context_builder import ContextResult, build_context
from app.services.embeddings import embed_query


def _normalize_title(title: str) -> str:
    """Нормализовать имя документа с сохранением PII-меток."""
    masked_title, _ = mask_pii(title)

    parts = re.split(
        r"(\[(?:PHONE|EMAIL|INN|CARD)_\d+\])",
        masked_title,
    )

    normalized = "".join(
        part if index % 2 else part.replace("_", " ").replace("-", " ")
        for index, part in enumerate(parts)
    )

    masked_normalized, _ = mask_pii(normalized)

    return masked_normalized

def _renumber_pii_placeholders(text: str) -> str:
    """Обеспечить последовательную нумерацию PII-меток."""
    counters: dict[str, int] = {}

    def replace(match: re.Match[str]) -> str:
        kind = match.group(1)
        counters[kind] = counters.get(kind, 0) + 1
        return f"[{kind}_{counters[kind]}]"

    return re.sub(
        r"\[(PHONE|EMAIL|INN|CARD)_\d+\]",
        replace,
        text,
    )

def build_search_query(
    conn: psycopg.Connection,
    document_ids: list[str],
    product_hint: str | None = None,
) -> str:
    """Сформировать поисковый запрос."""

    if product_hint and product_hint.strip():
        masked_hint, _ = mask_pii(product_hint.strip())
        return masked_hint

    titles = []

    for document_id in document_ids:
        document = get_document(conn, document_id)

        if document is None:
            raise ValueError(
                f"Документ не найден: {document_id}"
            )

        title = Path(document["filename"]).stem
        titles.append(_normalize_title(title))

    return _renumber_pii_placeholders(" ".join(titles))

def retrieve_fragments(
    conn: psycopg.Connection,
    document_ids: list[str],
    product_hint: str | None = None,
    limit: int = 10,
    similarity_threshold: float = 0.25,
) -> list[dict]:
    """Получить релевантные фрагменты из выбранных документов."""

    query = build_search_query(
        conn,
        document_ids,
        product_hint,
    )

    query_embedding = embed_query(query)

    return search_hybrid(
        conn,
        query=query,
        query_embedding=query_embedding,
        limit=limit,
        similarity_threshold=similarity_threshold,
        filters=SearchFilters(document_ids=document_ids),
    )


def retrieve_context(
    conn: psycopg.Connection,
    document_ids: list[str],
    product_hint: str | None = None,
    limit: int = 10,
    max_chars: int = 6000,
    similarity_threshold: float = 0.25,
) -> ContextResult:
    """Получить релевантный контекст из выбранных документов."""

    fragments = retrieve_fragments(
        conn,
        document_ids=document_ids,
        product_hint=product_hint,
        limit=limit,
        similarity_threshold=similarity_threshold,
    )

    return asyncio.run(
        _build_guarded_context(
            fragments,
            max_chars=max_chars,
        )
    )

async def _build_guarded_context(
    fragments: list[dict],
    max_chars: int,
) -> ContextResult:
    """Проверить фрагменты и сформировать безопасный контекст."""

    safe_fragments, report = await guard_context(fragments)

    context = build_context(
        safe_fragments,
        max_chars=max_chars,
    )

    report.context_chunks = len(context.fragment_ids)

    if report.needs_review or (fragments and not context.fragment_ids):
        report.blocked = True
        report.block_reason = (
            "Превышен порог подозрительных фрагментов"
            if report.needs_review
            else "Нет безопасного контекста"
        )

    context.guard_report = report.to_dict()

    return context

async def retrieve_context_async(
    conn: psycopg.Connection,
    document_ids: list[str],
    product_hint: str | None = None,
    limit: int = 10,
    max_chars: int = 6000,
    similarity_threshold: float = 0.25,
) -> ContextResult:
    """Асинхронно получить безопасный контекст для RAG."""

    fragments = await asyncio.to_thread(
        retrieve_fragments,
        conn,
        document_ids=document_ids,
        product_hint=product_hint,
        limit=limit,
        similarity_threshold=similarity_threshold,
    )

    return await _build_guarded_context(
        fragments,
        max_chars=max_chars,
    )
