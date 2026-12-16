import json
from unittest.mock import AsyncMock

import pytest

from app.schemas.cards import CardDraft
from app.services import structured
from app.services.json_utils import LLMJsonError, parse_llm_json
from app.services.structured import (
    CardValidationError,
    confidence_gate,
    regenerate_field,
    validate_or_retry,
)


@pytest.mark.parametrize(
    "response",
    [
        '{"title": "Чайник"}',
        '```json\n{"title": "Чайник"}\n```',
        'Результат: {"title": "Чайник"} Готово.',
    ],
)
def test_parse_llm_json(response):
    assert parse_llm_json(response) == {"title": "Чайник"}


@pytest.mark.parametrize("response", ["", "not json", "{broken"])
def test_parse_llm_json_invalid(response):
    with pytest.raises(LLMJsonError):
        parse_llm_json(response)


@pytest.mark.asyncio
async def test_validate_or_retry_success(monkeypatch):
    response = json.dumps(
        {
            "title": "Чайник",
            "description": "Электрический чайник",
        }
    )

    runner = AsyncMock(return_value=response)
    monkeypatch.setattr(structured, "run_agent", runner)

    draft = await validate_or_retry("Создай карточку")

    assert isinstance(draft, CardDraft)
    assert draft.title == "Чайник"
    assert runner.await_count == 1


@pytest.mark.asyncio
async def test_validate_or_retry_invalid_json(monkeypatch):
    runner = AsyncMock(
        side_effect=[
            "invalid json",
            json.dumps(
                {
                    "title": "Чайник",
                    "description": "Электрический чайник",
                }
            ),
        ]
    )

    monkeypatch.setattr(structured, "run_agent", runner)

    draft = await validate_or_retry("Создай карточку")

    assert draft.title == "Чайник"
    assert runner.await_count == 2

    repair_prompt = runner.await_args_list[1].args[1]

    assert "JSON" in repair_prompt


@pytest.mark.asyncio
async def test_validate_or_retry_exhausted(monkeypatch):
    runner = AsyncMock(return_value="")

    monkeypatch.setattr(structured, "run_agent", runner)

    with pytest.raises(CardValidationError):
        await validate_or_retry("Создай карточку")

    assert runner.await_count == 3


@pytest.mark.asyncio
async def test_regenerate_field(monkeypatch):
    draft = CardDraft(
        title="Исходный заголовок",
        description="Описание должно сохраниться",
        characteristics={"Мощность": "2200 Вт"},
        confidence=0.85,
    )

    runner = AsyncMock(
        return_value='{"title": "Новый заголовок"}'
    )

    monkeypatch.setattr(structured, "run_agent", runner)

    corrected = await regenerate_field(
        draft,
        "title",
        "Необходимо сократить заголовок",
    )

    assert corrected.title == "Новый заголовок"
    assert corrected.description == draft.description
    assert corrected.characteristics == draft.characteristics
    assert corrected.confidence == draft.confidence
    assert draft.title == "Исходный заголовок"

    assert runner.await_count == 1
    assert "title" in runner.await_args.args[1]


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [
        (0.30, "needs_review"),
        (0.69, "needs_review"),
        (0.70, "done"),
        (0.87, "done"),
    ],
)
def test_confidence_gate(monkeypatch, confidence, expected):
    monkeypatch.setattr(
        structured.settings,
        "confidence_threshold",
        0.7,
    )

    draft = CardDraft(
        title="Чайник",
        description="Описание",
        confidence=confidence,
    )

    assert confidence_gate(draft) == expected

@pytest.mark.asyncio
async def test_validate_or_retry_accepts_full_card_repair(
    monkeypatch,
):
    runner = AsyncMock(
        side_effect=[
            json.dumps(
                {
                    "title": "А" * 61,
                    "description": "Исходное описание",
                    "characteristics": {"Мощность": "2200 Вт"},
                    "confidence": 0.85,
                }
            ),
            json.dumps(
                {
                    "title": "Чайник",
                    "description": "Изменённое описание",
                    "characteristics": {"Мощность": "1000 Вт"},
                    "confidence": 0.50,
                }
            ),
        ]
    )

    monkeypatch.setattr(structured, "run_agent", runner)

    draft = await validate_or_retry("Создай карточку")

    assert draft.title == "Чайник"
    assert draft.description == "Исходное описание"
    assert draft.characteristics == {"Мощность": "2200 Вт"}
    assert draft.confidence == 0.85
    assert runner.await_count == 2
