from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from app.agents.prompts import judge_agent
from app.schemas import CardDraft, JudgeReport
from app.services.pipeline import judge_from_context


@pytest.mark.anyio
async def test_judge_from_context():
    context = (
        "[fragment_id: frag-001]\n"
        "Мощность: 2200 Вт."
    )

    product_hint = "Электрический чайник KTL-1700"

    draft = CardDraft(
        title=product_hint,
        description="Чайник мощностью 2200 Вт.",
        characteristics={"Мощность": "2200 Вт"},
        benefits=["Мощность 2200 Вт"],
        missing_fields=["Гарантия"],
        confidence=0.8,
        sources=[
            {
                "fragment_id": "frag-001",
                "description": "Мощность: 2200 Вт.",
            },
        ],
    )

    expected = JudgeReport(
        score=1.0,
        reasoning="Все утверждения подтверждены контекстом.",
        unsupported_claims=[],
    )

    with patch(
        "app.services.pipeline.run_agent",
        new_callable=AsyncMock,
        return_value=expected,
    ) as mock_run_agent:
        result = await judge_from_context(
            context=context,
            draft=draft,
            product_hint=product_hint,
        )

    mock_run_agent.assert_awaited_once()

    agent, prompt = mock_run_agent.call_args.args

    assert agent is judge_agent
    assert context in prompt
    assert product_hint in prompt
    assert draft.model_dump_json(indent=2) in prompt
    assert '"score"' in prompt
    assert '"reasoning"' in prompt
    assert '"unsupported_claims"' in prompt

    assert isinstance(result, JudgeReport)
    assert result == expected

@pytest.mark.anyio
async def test_judge_from_context_json_response():
    context = "Мощность: 2200 Вт."

    draft = CardDraft(
        title="Электрический чайник",
        description="Чайник мощностью 2200 Вт.",
        characteristics={"Мощность": "2200 Вт"},
        benefits=["Высокая мощность"],
        missing_fields=[],
        confidence=0.8,
    )

    expected = JudgeReport(
        score=0.5,
        reasoning="Подтверждена только часть утверждений.",
        unsupported_claims=["Высокая мощность"],
    )

    with patch(
        "app.services.pipeline.run_agent",
        new_callable=AsyncMock,
        return_value=expected.model_dump_json(),
    ):
        result = await judge_from_context(
            context=context,
            draft=draft,
        )

    assert isinstance(result, JudgeReport)
    assert result == expected

@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_judge_report_invalid_score(score):
    with pytest.raises(ValidationError):
        JudgeReport(
            score=score,
            reasoning="Тестовая оценка.",
        )


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
def test_judge_report_valid_score(score):
    report = JudgeReport(
        score=score,
        reasoning="Тестовая оценка.",
    )

    assert report.score == score
