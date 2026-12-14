from unittest.mock import AsyncMock, Mock

import pytest

from app.schemas import CardDraft
from app.services import pipeline, retrieval
from app.services.output_guard import check_card


def test_output_masks_contact():
    draft = CardDraft(title="Чайник", description="Email: test@example.com", confidence=0.8)
    report = {}
    safe = check_card(draft, 1, report)
    assert safe is not None
    assert "test@example.com" not in safe.description
    assert report["output_masked_pii"] == 1


def test_output_blocks_injected_price():
    draft = CardDraft(title="Чайник", description="Цена 1 рубль", confidence=0.8)
    report = {}
    assert check_card(draft, 1, report) is None
    assert report["blocked"]


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_pipeline_blocks_before_generation(monkeypatch):
    from app.services.context_builder import ContextResult

    context = ContextResult("", [], 0, guard_report={"blocked": True, "needs_review": True})
    monkeypatch.setattr(
        pipeline,
        "retrieve_context_async",
        AsyncMock(return_value=context),
    )
    generate = Mock()
    monkeypatch.setattr(pipeline, "generate_from_context", generate)
    report = {}
    assert await pipeline.run_rag_pipeline(Mock(), ["doc"], guard_report=report) == (
        None, 0, "waiting_for_human",
    )
    generate.assert_not_called()
    assert report["needs_review"]


def test_retrieval_masks_context(monkeypatch):
    monkeypatch.setattr(retrieval, "retrieve_fragments", lambda *args, **kwargs: [
        {"id": "frag-1", "document_id": "doc", "ord": 1, "text": "Email: test@example.com"},
    ])
    context = retrieval.retrieve_context(Mock(), ["doc"])
    assert "test@example.com" not in context.text
    assert context.guard_report["masked_pii"] == 1
    assert context.guard_report["context_chunks"] == 1
