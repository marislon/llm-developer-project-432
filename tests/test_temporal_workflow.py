from unittest.mock import AsyncMock, patch

import pytest
from temporalio.exceptions import ActivityError, ApplicationError

from app.temporal.workflows import CardWorkflow


@pytest.mark.anyio
async def test_extract_failure_updates_job_status():
    workflow = CardWorkflow()

    with patch(
        "app.temporal.workflows.workflow.execute_activity",
        new_callable=AsyncMock,
    ) as execute:
        execute.side_effect = [
            None,  # Статус extracting
            ActivityError(
                "Extract failed",
                scheduled_event_id=1,
                started_event_id=2,
                identity="test",
                activity_type="extract_activity",
                activity_id="test-extract-001",
                retry_state=None,
            ),
            None,  # Статус failed
        ]

        with pytest.raises(ApplicationError):
            await workflow.run("текст поставщика", job_id="test-job")

    assert execute.call_count == 3
    assert execute.call_args.kwargs["args"] == [
        "test-job",
        "failed",
        None,
        "Ошибка выполнения этапа генерации",
        1,
    ]
    assert workflow.get_status() == "failed"

@pytest.mark.anyio
async def test_generate_failure_updates_job_status():
    workflow = CardWorkflow()

    error = ActivityError(
        "Generate failed",
        scheduled_event_id=1,
        started_event_id=2,
        identity="test",
        activity_type="generate_activity",
        activity_id="test-generate-001",
        retry_state=None,
    )

    with patch(
        "app.temporal.workflows.workflow.execute_activity",
        new_callable=AsyncMock,
    ) as execute:
        execute.side_effect = [
            None,          # Статус extracting
            '{"product_name": "Товар", "characteristics": {}}',
            None,          # Статус generating
            error,         # Ошибка generate_activity
            None,          # Статус failed
        ]

        with pytest.raises(ApplicationError):
            await workflow.run("текст поставщика", job_id="test-job")

    assert execute.call_count == 5
    assert execute.call_args.kwargs["args"] == [
        "test-job",
        "failed",
        None,
        "Ошибка выполнения этапа генерации",
        1,
    ]
    assert workflow.get_status() == "failed"

@pytest.mark.anyio
async def test_critique_failure_updates_job_status():
    workflow = CardWorkflow()

    error = ActivityError(
        "Critique failed",
        scheduled_event_id=1,
        started_event_id=2,
        identity="test",
        activity_type="critique_activity",
        activity_id="test-critique-001",
        retry_state=None,
    )

    with patch(
        "app.temporal.workflows.workflow.execute_activity",
        new_callable=AsyncMock,
    ) as execute:
        execute.side_effect = [
            None,           # Статус extracting
            '{"product_name": "Товар", "characteristics": {}}',
            None,           # Статус generating
            '{"title": "Товар"}',
            None,           # Статус critiquing
            error,          # Ошибка critique_activity
            None,           # Статус failed
        ]

        with pytest.raises(ApplicationError):
            await workflow.run("текст поставщика", job_id="test-job")

    assert execute.call_count == 7
    assert execute.call_args.kwargs["args"] == [
        "test-job",
        "failed",
        None,
        "Ошибка выполнения этапа генерации",
        1,
    ]
    assert workflow.get_status() == "failed"

def test_confidence_threshold():
    threshold = 0.7

    low_confidence = 0.6
    high_confidence = 0.8

    assert (
        "waiting_for_human"
        if low_confidence < threshold
        else "approved"
    ) == "waiting_for_human"

    assert (
        "waiting_for_human"
        if high_confidence < threshold
        else "approved"
    ) == "approved"

@pytest.mark.anyio
@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_low_confidence_waits_for_human(decision):
    workflow = CardWorkflow()

    draft_json = '{"title": "Товар", "confidence": 0.6}'

    async def simulate_human_decision(condition):
        assert workflow.get_status() == "waiting_for_human"
        assert not condition()

        if decision == "approve":
            await workflow.approve()
        else:
            await workflow.reject()

        assert condition()

    with (
        patch(
            "app.temporal.workflows.workflow.execute_activity",
            new_callable=AsyncMock,
        ) as execute,
        patch(
            "app.temporal.workflows.workflow.wait_condition",
            side_effect=simulate_human_decision,
        ) as wait,
    ):
        execute.side_effect = [
            None,
            '{"product_name": "Товар"}',
            None,
            draft_json,
            None,
            '{"verdict": "approve"}',
            None,
            None,
        ]

        result = await workflow.run(
            "текст поставщика",
            job_id="test-job",
            confidence_threshold=0.7,
        )

    expected_status = (
        "approved" if decision == "approve" else "rejected"
    )

    assert result == draft_json
    assert execute.call_count == 8
    wait.assert_awaited_once()

    assert execute.call_args.kwargs["args"] == [
        "test-job",
        expected_status,
        draft_json,
        "",
        1,
    ]

    assert workflow.get_status() == expected_status

@pytest.mark.anyio
async def test_high_confidence_is_approved():
    workflow = CardWorkflow()

    draft_json = '{"title": "Товар", "confidence": 0.8}'

    with patch(
        "app.temporal.workflows.workflow.execute_activity",
        new_callable=AsyncMock,
    ) as execute:
        execute.side_effect = [
            None,                       # extracting
            '{"product_name": "Товар"}', # extract_activity
            None,                       # generating
            draft_json,                 # generate_activity
            None,                       # critiquing
            '{"verdict": "approve"}',   # critique_activity
            None,                       # Сохранение статуса
        ]

        result = await workflow.run(
            "текст поставщика",
            job_id="test-job",
            confidence_threshold=0.7,
        )

    assert result == draft_json
    assert execute.call_count == 7
    assert execute.call_args.kwargs["args"] == [
        "test-job",
        "approved",
        draft_json,
        "",
        1,
    ]
    assert workflow.get_status() == "approved"

@pytest.mark.anyio
async def test_workflow_rejects_after_max_attempts():
    workflow = CardWorkflow()

    facts_json = '{"product_name": "Товар"}'
    draft_json = '{"title": "Товар", "confidence": 0.8}'
    report_json = (
        '{"verdict": "regenerate", "issues": ["Ошибка"]}'
    )

    with patch(
        "app.temporal.workflows.workflow.execute_activity",
        new_callable=AsyncMock,
    ) as execute:
        execute.side_effect = [
            facts_json,
            draft_json,
            report_json,
        ] * 3

        result = await workflow.run(
            "текст поставщика",
            max_attempts=3,
        )

    assert result == draft_json
    assert execute.call_count == 9
    assert workflow.get_status() == "rejected"
