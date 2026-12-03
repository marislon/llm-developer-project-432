import json
from unittest.mock import AsyncMock, Mock

import pytest

from app.schemas import JudgeReport
from app.services.evaluation import (
    build_report,
    evaluate_dataset,
    evaluate_document,
    load_golden_cards,
    mean_metric,
    save_report,
    select_documents,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def golden_cards():
    return {
        "documents": {
            "blender_passport.pdf": {},
            "kettle_manual.pdf": {},
            "blender_kp.docx": {},
            "kettle_spec.xlsx": {},
            "boiler_scan.pdf": {},
        },
        "eval_defaults": [
            "blender_passport.pdf",
            "kettle_manual.pdf",
        ],
    }


def test_load_golden_cards(tmp_path, golden_cards):
    path = tmp_path / "golden_cards.json"

    path.write_text(
        json.dumps(golden_cards, ensure_ascii=False),
        encoding="utf-8",
    )

    assert load_golden_cards(path) == golden_cards


def test_select_documents_default(golden_cards):
    assert select_documents(golden_cards) == [
        "blender_passport.pdf",
        "kettle_manual.pdf",
    ]


def test_select_documents_full(golden_cards):
    assert select_documents(golden_cards, full=True) == [
        "blender_passport.pdf",
        "kettle_manual.pdf",
        "blender_kp.docx",
        "kettle_spec.xlsx",
        "boiler_scan.pdf",
    ]

@pytest.mark.anyio
async def test_evaluate_document_success(monkeypatch):
    conn = Mock()

    expected = {
        "product": "МиксерПро 800",
        "characteristics": {
            "Мощность": "800 Вт",
            "Гарантия": "24 месяца",
        },
        "source_probes": {
            "Мощность": {
                "page": 1,
                "text_contains": "800 Вт",
            },
        },
    }

    draft = Mock()
    draft.characteristics = {
        "Мощность": "800Вт",
        "Гарантия": "12 месяцев",
    }
    draft.sources = [
        Mock(fragment_id="fragment-1"),
    ]

    fragments = [
        {
            "id": "fragment-1",
            "document_id": "document-1",
            "page": 1,
            "text": "Мощность: 800 Вт",
        },
    ]

    context = (
        "[fragment_id: fragment-1]\n"
        "Мощность: 800 Вт"
    )

    judge_report = JudgeReport(
        score=0.5,
        reasoning="Мощность подтверждена, гарантия не подтверждена.",
        unsupported_claims=["Гарантия: 12 месяцев"],
    )

    find_document = Mock(return_value="document-1")
    generate_card = AsyncMock(
        return_value=(draft, 1, "approved", context),
    )
    find_fragments = Mock(return_value=fragments)
    judge = AsyncMock(return_value=judge_report)

    monkeypatch.setattr(
        "app.services.evaluation.get_indexed_document_by_filename",
        find_document,
    )
    monkeypatch.setattr(
        "app.services.evaluation.run_rag_pipeline_with_context",
        generate_card,
    )
    monkeypatch.setattr(
        "app.services.evaluation.get_fragments_by_ids",
        find_fragments,
    )
    monkeypatch.setattr(
        "app.services.evaluation.judge_from_context",
        judge,
    )

    result = await evaluate_document(
        conn,
        "blender_passport.pdf",
        expected,
    )

    assert result["filename"] == "blender_passport.pdf"
    assert result["document_id"] == "document-1"
    assert result["status"] == "approved"
    assert result["attempts"] == 1
    assert result["characteristics_accuracy"] == 0.5
    assert result["citation_accuracy"] == 1.0
    assert result["groundedness"] == 0.5
    assert result["judge_report"] == judge_report.model_dump()
    assert result["judge_error"] is None

    generate_card.assert_awaited_once_with(
        conn,
        document_ids=["document-1"],
        product_hint="МиксерПро 800",
    )

    find_fragments.assert_called_once_with(
        conn,
        ["fragment-1"],
    )

    judge.assert_awaited_once_with(
        context=context,
        draft=draft,
        product_hint="МиксерПро 800",
    )

@pytest.mark.anyio
async def test_evaluate_document_not_indexed(monkeypatch):
    conn = Mock()

    find_document = Mock(return_value=None)
    generate_card = AsyncMock()

    monkeypatch.setattr(
        "app.services.evaluation.get_indexed_document_by_filename",
        find_document,
    )

    monkeypatch.setattr(
        "app.services.evaluation.run_rag_pipeline_with_context",
        generate_card,
    )

    result = await evaluate_document(
        conn,
        "boiler_scan.pdf",
        {},
    )

    assert result["filename"] == "boiler_scan.pdf"
    assert result["document_id"] is None
    assert result["status"] == "skipped"
    assert result["attempts"] == 0
    assert result["characteristics_accuracy"] is None
    assert result["citation_accuracy"] is None
    assert result["groundedness"] is None
    assert result["judge_report"] is None
    assert result["judge_error"] is None

    find_document.assert_called_once_with(
        conn,
        "boiler_scan.pdf",
    )

    generate_card.assert_not_called()

@pytest.mark.anyio
async def test_evaluate_dataset_default(
    monkeypatch,
    golden_cards,
):
    conn = Mock()

    expected_results = [
        {
            "filename": "blender_passport.pdf",
            "status": "approved",
        },
        {
            "filename": "kettle_manual.pdf",
            "status": "approved",
        },
    ]

    evaluate = AsyncMock(
        side_effect=expected_results,
    )

    monkeypatch.setattr(
        "app.services.evaluation.evaluate_document",
        evaluate,
    )

    results = await evaluate_dataset(
        conn,
        golden_cards,
    )

    assert results == expected_results
    assert evaluate.await_count == 2

    assert [
        call.args[1]
        for call in evaluate.await_args_list
    ] == golden_cards["eval_defaults"]

@pytest.mark.anyio
async def test_evaluate_dataset_full(
    monkeypatch,
    golden_cards,
):
    conn = Mock()

    filenames = list(golden_cards["documents"])

    expected_results = [
        {
            "filename": filename,
            "status": (
                "skipped"
                if filename == "boiler_scan.pdf"
                else "approved"
            ),
        }
        for filename in filenames
    ]

    evaluate = AsyncMock(
        side_effect=expected_results,
    )

    monkeypatch.setattr(
        "app.services.evaluation.evaluate_document",
        evaluate,
    )

    results = await evaluate_dataset(
        conn,
        golden_cards,
        full=True,
    )

    assert results == expected_results
    assert evaluate.await_count == 5

    assert [
        call.args[1]
        for call in evaluate.await_args_list
    ] == filenames

    assert results[-1]["status"] == "skipped"

@pytest.mark.anyio
async def test_evaluate_dataset_continues_after_error(
    monkeypatch,
    golden_cards,
):
    conn = Mock()

    successful_result = {
        "filename": "kettle_manual.pdf",
        "status": "approved",
        "characteristics_accuracy": 0.8,
        "citation_accuracy": 1.0,
        "groundedness": 0.9,
    }

    evaluate = AsyncMock(
        side_effect=[
            TimeoutError("LLM timeout"),
            successful_result,
        ],
    )

    monkeypatch.setattr(
        "app.services.evaluation.evaluate_document",
        evaluate,
    )

    results = await evaluate_dataset(
        conn,
        golden_cards,
    )

    assert len(results) == 2
    assert evaluate.await_count == 2

    assert results[0]["filename"] == "blender_passport.pdf"
    assert results[0]["status"] == "failed"
    assert results[0]["reason"] == "LLM timeout"
    assert results[0]["attempts"] is None
    assert results[0]["characteristics_accuracy"] is None
    assert results[0]["citation_accuracy"] is None
    assert results[0]["groundedness"] is None
    assert results[0]["judge_report"] is None
    assert results[0]["judge_error"] is None

    assert results[1] == successful_result

@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.8, 0.6], 0.7),
        ([0.8, None, 0.6], 0.7),
        ([1.0, 0.0], 0.5),
        ([None, None], None),
        ([], None),
        ([0.8], 0.8),
        ([0.0, 0.0], 0.0),
    ],
)
def test_mean_metric(values, expected):
    results = [
        {"characteristics_accuracy": value}
        for value in values
    ]

    result = mean_metric(
        results,
        "characteristics_accuracy",
    )

    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)

def test_build_report():
    results = [
        {
            "filename": "blender_passport.pdf",
            "status": "approved",
            "characteristics_accuracy": 0.8,
            "citation_accuracy": 1.0,
            "groundedness": 0.9,
        },
        {
            "filename": "kettle_manual.pdf",
            "status": "rejected",
            "characteristics_accuracy": 0.6,
            "citation_accuracy": 0.5,
            "groundedness": 0.7,
        },
        {
            "filename": "boiler_scan.pdf",
            "status": "skipped",
            "characteristics_accuracy": None,
            "citation_accuracy": None,
            "groundedness": None,
        },
        {
            "filename": "blender_kp.docx",
            "status": "failed",
            "characteristics_accuracy": None,
            "citation_accuracy": None,
            "groundedness": None,
        },
    ]

    report = build_report(results)
    summary = report["summary"]

    assert summary["total_documents"] == 4
    assert summary["characteristics_evaluated"] == 2
    assert summary["citations_evaluated"] == 2
    assert summary["groundedness_evaluated"] == 2
    assert summary["approved"] == 1
    assert summary["rejected"] == 1
    assert summary["skipped"] == 1
    assert summary["failed"] == 1

    assert summary[
        "mean_characteristics_accuracy"
    ] == pytest.approx(0.7)

    assert summary[
        "mean_citation_accuracy"
    ] == pytest.approx(0.75)
    assert summary["mean_groundedness"] == pytest.approx(0.8)
    assert report["documents"] == results

def test_save_report(tmp_path):
    report = {
        "summary": {
            "total_documents": 1,
            "mean_characteristics_accuracy": 0.8,
            "mean_citation_accuracy": 1.0,
            "mean_groundedness": 0.9,
            "groundedness_evaluated": 1,
        },
        "documents": [
            {
                "filename": "blender_passport.pdf",
                "status": "approved",
                "product": "МиксерПро 800",
                "groundedness": 0.9,
                "judge_report": {
                    "score": 0.9,
                    "reasoning": "Большинство утверждений подтверждено.",
                    "unsupported_claims": ["Увеличенный срок службы"],
                },
                "judge_error": None,
            },
        ],
    }

    path = tmp_path / "reports" / "evaluation.json"

    save_report(report, path)

    assert path.exists()
    assert path.is_file()

    content = path.read_text(encoding="utf-8")

    assert "МиксерПро 800" in content
    assert json.loads(content) == report

@pytest.mark.anyio
async def test_evaluate_document_judge_timeout(monkeypatch):
    conn = Mock()

    expected = {
        "product": "МиксерПро 800",
        "characteristics": {
            "Мощность": "800 Вт",
        },
        "source_probes": {
            "Мощность": {
                "page": 1,
                "text_contains": "800 Вт",
            },
        },
    }

    draft = Mock()
    draft.characteristics = {"Мощность": "800 Вт"}
    draft.sources = [
        Mock(fragment_id="fragment-1"),
    ]

    fragments = [
        {
            "id": "fragment-1",
            "document_id": "document-1",
            "page": 1,
            "text": "Мощность: 800 Вт",
        },
    ]

    context = (
        "[fragment_id: fragment-1]\n"
        "Мощность: 800 Вт"
    )

    monkeypatch.setattr(
        "app.services.evaluation.get_indexed_document_by_filename",
        Mock(return_value="document-1"),
    )

    monkeypatch.setattr(
        "app.services.evaluation.run_rag_pipeline_with_context",
        AsyncMock(
            return_value=(draft, 1, "approved", context),
        ),
    )

    monkeypatch.setattr(
        "app.services.evaluation.get_fragments_by_ids",
        Mock(return_value=fragments),
    )

    judge = AsyncMock(
        side_effect=TimeoutError("Judge timeout"),
    )

    monkeypatch.setattr(
        "app.services.evaluation.judge_from_context",
        judge,
    )

    result = await evaluate_document(
        conn,
        "blender_passport.pdf",
        expected,
    )

    assert result["status"] == "approved"
    assert result["characteristics_accuracy"] == 1.0
    assert result["citation_accuracy"] == 1.0
    assert result["groundedness"] is None
    assert result["judge_report"] is None
    assert result["judge_error"] == "Judge timeout"

    judge.assert_awaited_once_with(
        context=context,
        draft=draft,
        product_hint="МиксерПро 800",
    )
