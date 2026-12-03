"""Организация оценки качества генерации карточек товаров."""

import json
from pathlib import Path

import psycopg
from openai import APIError

from app.repositories.documents import get_indexed_document_by_filename
from app.repositories.fragments import get_fragments_by_ids
from app.services.metrics import (
    characteristics_accuracy,
    citation_accuracy,
)
from app.services.pipeline import run_rag_pipeline_with_context
from app.services.steps import judge_from_context

GOLDEN_CARDS_PATH = Path("data/golden_cards.json")


def load_golden_cards(
    path: Path = GOLDEN_CARDS_PATH,
) -> dict:
    """Загрузить эталонный набор карточек товаров."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def select_documents(
    golden_cards: dict,
    full: bool = False,
) -> list[str]:
    """Выбрать документы для оценки качества."""
    if full:
        return list(golden_cards["documents"])

    return list(golden_cards["eval_defaults"])


async def evaluate_document(
    conn: psycopg.Connection,
    filename: str,
    expected: dict,
) -> dict:
    """Оценить качество генерации по одному документу."""
    document_id = get_indexed_document_by_filename(
        conn,
        filename,
    )

    if document_id is None:
        return {
            "filename": filename,
            "document_id": None,
            "status": "skipped",
            "reason": "Indexed document not found",
            "attempts": 0,
            "characteristics_accuracy": None,
            "citation_accuracy": None,
            "groundedness": None,
            "judge_report": None,
            "judge_error": None,
        }

    draft, attempts, status, context = (
        await run_rag_pipeline_with_context(
            conn,
            document_ids=[document_id],
            product_hint=expected["product"],
        )
    )

    fragment_ids = [
        source.fragment_id
        for source in draft.sources
        if source.fragment_id is not None
    ]

    fragments = get_fragments_by_ids(
        conn,
        fragment_ids,
    )
    judge_report = None
    judge_error = None

    try:
        judge_report = await judge_from_context(
            context=context,
            draft=draft,
            product_hint=expected["product"],
        )
    except (APIError, TimeoutError, ValueError) as exc:
        judge_error = str(exc)

    return {
        "filename": filename,
        "document_id": document_id,
        "status": status,
        "attempts": attempts,
        "characteristics_accuracy": characteristics_accuracy(
            expected["characteristics"],
            draft.characteristics,
        ),
        "citation_accuracy": citation_accuracy(
            expected["source_probes"],
            draft.sources,
            fragments,
            document_id,
        ),
        "groundedness": (
            judge_report.score
            if judge_report is not None
            else None
        ),
        "judge_report": (
            judge_report.model_dump()
            if judge_report is not None
            else None
        ),
        "judge_error": judge_error,
    }
async def evaluate_dataset(
    conn: psycopg.Connection,
    golden_cards: dict,
    full: bool = False,
) -> list[dict]:
    """Выполнить оценку выбранного набора документов."""
    filenames = select_documents(golden_cards, full=full)
    results = []

    for filename in filenames:
        expected = golden_cards["documents"][filename]

        try:
            result = await evaluate_document(
                conn,
                filename,
                expected,
            )

        except (APIError, TimeoutError, ValueError) as exc:
            result = {
                "filename": filename,
                "document_id": None,
                "status": "failed",
                "reason": str(exc),
                "attempts": None,
                "characteristics_accuracy": None,
                "citation_accuracy": None,
                "groundedness": None,
                "judge_report": None,
                "judge_error": None,
            }

        results.append(result)

    return results

def mean_metric(
    results: list[dict],
    metric_name: str,
) -> float | None:
    """Рассчитать среднее значение метрики по документам."""
    values = [
        result[metric_name]
        for result in results
        if result.get(metric_name) is not None
    ]

    if not values:
        return None

    return sum(values) / len(values)

def build_report(results: list[dict]) -> dict:
    """Сформировать итоговый отчёт об оценке качества."""
    return {
        "summary": {
            "total_documents": len(results),
            "characteristics_evaluated": sum(
                result.get("characteristics_accuracy") is not None
                for result in results
            ),
            "citations_evaluated": sum(
                result.get("citation_accuracy") is not None
                for result in results
            ),
            "groundedness_evaluated": sum(
                result.get("groundedness") is not None
                for result in results
            ),
            "approved": sum(
                result["status"] == "approved"
                for result in results
            ),
            "rejected": sum(
                result["status"] == "rejected"
                for result in results
            ),
            "skipped": sum(
                result["status"] == "skipped"
                for result in results
            ),
            "failed": sum(
                result["status"] == "failed"
                for result in results
            ),
            "mean_characteristics_accuracy": mean_metric(
                results,
                "characteristics_accuracy",
            ),
            "mean_citation_accuracy": mean_metric(
                results,
                "citation_accuracy",
            ),
            "mean_groundedness": mean_metric(
                results,
                "groundedness",
            ),
        },
        "documents": results,
    }

def save_report(
    report: dict,
    path: Path,
) -> None:
    """Сохранить отчёт об оценке качества в JSON-файл."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )
