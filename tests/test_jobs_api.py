from unittest.mock import AsyncMock, Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import settings
from app.routers import jobs


def test_create_job_starts_temporal(monkeypatch):
    app = FastAPI()
    app.include_router(jobs.router)

    create_job = Mock(return_value=("test-job", True))
    temporal_client = AsyncMock()

    monkeypatch.setattr(
        jobs.jobs_repo,
        "create_job_with_connection",
        create_job,
    )
    monkeypatch.setattr(
        jobs,
        "get_temporal_client",
        AsyncMock(return_value=temporal_client),
    )

    with TestClient(app) as client:
        response = client.post(
            "/jobs",
            json={"supplier_text": "Описание товара"},
            headers={"Idempotency-Key": "test-key"},
        )

    assert response.status_code == 202
    assert response.json() == {
        "id": "test-job",
        "status": "pending",
    }

    create_job.assert_called_once_with(
        {"supplier_text": "Описание товара"},
        "test-key",
    )

    temporal_client.start_workflow.assert_awaited_once_with(
        "CardWorkflow",
        args=[
            "Описание товара",
            3,
            "test-job",
            settings.confidence_threshold,
        ],
        id="test-job",
        task_queue=settings.temporal_task_queue,
    )


def test_repeated_job_does_not_start_workflow(monkeypatch):
    app = FastAPI()
    app.include_router(jobs.router)

    monkeypatch.setattr(
        jobs.jobs_repo,
        "create_job_with_connection",
        Mock(
            side_effect=[
                ("test-job", True),
                ("test-job", False),
            ]
        ),
    )

    temporal_client = AsyncMock()

    monkeypatch.setattr(
        jobs,
        "get_temporal_client",
        AsyncMock(return_value=temporal_client),
    )

    with TestClient(app) as client:
        responses = [
            client.post(
                "/jobs",
                json={"supplier_text": "Описание товара"},
                headers={"Idempotency-Key": "test-key"},
            )
            for _ in range(2)
        ]

    assert all(r.status_code == 202 for r in responses)
    assert responses[0].json() == responses[1].json()

    temporal_client.start_workflow.assert_awaited_once()


def test_get_unknown_job_returns_404(monkeypatch):
    app = FastAPI()
    app.include_router(jobs.router)

    monkeypatch.setattr(
        jobs.jobs_repo,
        "get_job_by_id",
        Mock(return_value=None),
    )

    with TestClient(app) as client:
        response = client.get("/jobs/unknown-job")

    assert response.status_code == 404
