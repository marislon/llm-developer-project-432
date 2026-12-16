"""Тесты пайплайна с mock-агентами: без LM Studio и без сети."""
import asyncio
import json

import pytest

from app.llm import client as llm_client
from app.schemas import CardDraft, CritiqueReport, SupplierFacts
from app.services import pipeline, structured


def _facts() -> SupplierFacts:
    return SupplierFacts(
        product_name="Блендер погружной «МиксерПро 800»",
        characteristics={"Мощность": "800 Вт", "Питание": "220 В"},
    )


def _draft(title="МиксерПро 800 — блендер 800 Вт") -> CardDraft:
    return CardDraft(
        title=title,
        description="Погружной блендер с металлической ножкой и турбо-режимом.",
        characteristics={"Мощность": "800 Вт"},
        benefits=["Металлическая ножка", "6 скоростей"],
        confidence=0.8,
    )


@pytest.fixture
def fake_llm(monkeypatch):
    """Подменяем run_agent: сценарий задаётся тестом."""
    calls = {"n": 0}
    scenario: list = []
    models: list[str] = []

    async def fake_run(agent, prompt):
        models.append(agent.model)
        result = scenario[calls["n"]]
        calls["n"] += 1
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(pipeline, "run_agent", fake_run)
    return {
        "scenario": scenario,
        "calls": calls,
        "models": models,
    }


def test_extract_parses_json_with_markdown_fencing(fake_llm):
    fake_llm["scenario"].append("```json\n" + _facts().model_dump_json() + "\n```")
    facts = asyncio.run(pipeline.extract("текст поставщика"))
    assert facts.product_name.startswith("Блендер")
    assert facts.characteristics["Мощность"] == "800 Вт"


def test_pipeline_approves_on_first_critique(fake_llm):
    fake_llm["scenario"] += [_facts(), _draft().model_dump_json(), CritiqueReport(verdict="approve")]
    draft, attempts, verdict, status = asyncio.run(pipeline.run_pipeline("текст"))
    assert verdict == "approved"
    assert status == "done"
    assert attempts == 1
    assert draft.title.startswith("МиксерПро")


def test_pipeline_regenerates_until_max_attempts(fake_llm):
    fake_llm["scenario"] += [
        _facts(),
        _draft().model_dump_json(),
        CritiqueReport(
            verdict="regenerate",
            issues=["заголовок длинный"],
        ),
        _facts(),
        _draft().model_dump_json(),
        CritiqueReport(
            verdict="regenerate",
            issues=["много воды"],
        ),
        _facts(),
        _draft().model_dump_json(),
        CritiqueReport(
            verdict="regenerate",
            issues=["всё ещё вода"],
        ),
    ]

    draft, attempts, verdict, status = asyncio.run(pipeline.run_pipeline("текст", max_attempts=3))
    assert verdict == "rejected"
    assert status == "rejected"
    assert fake_llm["calls"]["n"] == 9
    assert attempts == 3
    assert draft is not None


def test_run_agent_retries_on_429(monkeypatch):
    """429 → пауза → повтор. 4xx без повтора — см. test_run_agent_no_retry_on_4xx."""
    from openai import APIStatusError

    class FakeResult:
        final_output = "ok"

    err = APIStatusError.__new__(APIStatusError)
    err.status_code = 429

    calls = {"n": 0}
    sleeps: list[float] = []

    class FakeRunner:
        @staticmethod
        async def run(agent, prompt, *, hooks=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise err
            return FakeResult()

    async def fake_sleep(sec):
        sleeps.append(sec)

    class FakeAgent:
        name = "test"
        model = "qwen2.5:3b"

    monkeypatch.setattr(llm_client.settings, "llm_min_request_interval_s", 0.0)
    monkeypatch.setattr(llm_client, "setup_llm", lambda: None)
    monkeypatch.setattr(llm_client, "Runner", FakeRunner)
    monkeypatch.setattr(llm_client.asyncio, "sleep", fake_sleep)

    out = asyncio.run(llm_client.run_agent(FakeAgent(), "x"))
    assert out == "ok"
    assert calls["n"] == 2
    assert len(sleeps) == 1


def test_run_agent_no_retry_on_4xx(monkeypatch):
    from openai import APIStatusError

    err = APIStatusError.__new__(APIStatusError)
    err.status_code = 400

    calls = {"n": 0}

    class FakeRunner:
        @staticmethod
        async def run(agent, prompt, *, hooks=None):
            calls["n"] += 1
            raise err

    class FakeAgent:
        name = "test"
        model = "qwen2.5:3b"

    monkeypatch.setattr(llm_client, "setup_llm", lambda: None)
    monkeypatch.setattr(llm_client, "Runner", FakeRunner)

    with pytest.raises(APIStatusError):
        asyncio.run(llm_client.run_agent(FakeAgent(), "x"))
    assert calls["n"] == 1  # без повторов


def test_retryable_classification():
    assert llm_client._retryable(Exception("x")) is False
    assert llm_client._retryable(ValueError("x")) is False

def test_pipeline_sparse_supplier_data(fake_llm):
    facts = SupplierFacts(
        product_name="Блендер",
        characteristics={},
        missing_fields=["Мощность", "Гарантия"],
    )

    draft = CardDraft(
        title="Блендер",
        description="Блендер с неуточнёнными характеристиками.",
        characteristics={},
        benefits=[],
        missing_fields=["Мощность", "Гарантия"],
        confidence=0.4,
    )

    fake_llm["scenario"] += [
        facts,
        draft.model_dump_json(),
        CritiqueReport(verdict="approve"),
    ]

    result, attempts, verdict, status = asyncio.run(
        pipeline.run_pipeline("Блендер")
    )

    assert result.missing_fields
    assert result.confidence < 0.7
    assert attempts == 1
    assert verdict == "approved"
    assert status == "needs_review"

def test_pipeline_two_model_policy(fake_llm, monkeypatch):
    monkeypatch.setattr(
        pipeline.extractor_agent, "model", "test-cheap-model"
    )
    monkeypatch.setattr(
        pipeline.generator_agent, "model", "test-main-model"
    )
    monkeypatch.setattr(
        pipeline.critic_agent, "model", "test-cheap-model"
    )

    fake_llm["scenario"] += [
        _facts(),
        _draft().model_dump_json(),
        CritiqueReport(verdict="approve"),
    ]

    draft, attempts, verdict, status = asyncio.run(
        pipeline.run_pipeline("текст поставщика")
    )

    assert verdict == "approved"
    assert status == "done"
    assert attempts == 1
    assert draft is not None

    assert fake_llm["models"] == [
        "test-cheap-model",
        "test-main-model",
        "test-cheap-model",
    ]

def test_healing_uses_cheap_model(fake_llm, monkeypatch):
    monkeypatch.setattr(
        pipeline.generator_agent, "model", "test-main-model"
    )
    monkeypatch.setattr(
        structured.settings, "llm_cheap_model", "test-cheap-model"
    )

    fake_llm["scenario"] += [
        "Невалидный JSON",
        _draft().model_dump_json(),
    ]

    draft = asyncio.run(pipeline.generate(_facts()))

    assert draft == _draft()
    assert fake_llm["calls"]["n"] == 2

    assert fake_llm["models"] == [
        "test-main-model",
        "test-cheap-model",
    ]

    assert pipeline.generator_agent.model == "test-main-model"


def test_field_repair_uses_cheap_model(fake_llm, monkeypatch):
    monkeypatch.setattr(
        pipeline.generator_agent, "model", "test-main-model"
    )
    monkeypatch.setattr(
        structured.settings, "llm_cheap_model", "test-cheap-model"
    )

    invalid_draft = _draft().model_dump()
    invalid_draft["confidence"] = 1.5

    fake_llm["scenario"] += [
        json.dumps(invalid_draft, ensure_ascii=False),
        '{"confidence": 0.8}',
    ]

    draft = asyncio.run(pipeline.generate(_facts()))

    assert draft == _draft()
    assert fake_llm["calls"]["n"] == 2

    assert fake_llm["models"] == [
        "test-main-model",
        "test-cheap-model",
    ]

    assert pipeline.generator_agent.model == "test-main-model"

def test_supplier_facts_without_product_name():
    facts = SupplierFacts.model_validate(
        {
            "characteristics": {"Мощность": "800 Вт"},
            "missing_fields": ["Вес"],
        }
    )

    assert facts.product_name == ""
    assert facts.characteristics == {"Мощность": "800 Вт"}
    assert facts.missing_fields == ["Вес"]
