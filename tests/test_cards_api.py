from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers import cards
from app.schemas.cards import CardDraft
from app.services.structured import CardValidationError


def test_create_card_success(monkeypatch):
    draft = CardDraft(
        title="Чайник",
        description="Электрический чайник",
        confidence=0.85,
    )

    runner = AsyncMock(
        return_value=(draft, 1, "approved", "done")
    )

    monkeypatch.setattr(cards, "run_pipeline", runner)

    app = FastAPI()
    app.include_router(cards.router)

    with TestClient(app) as client:
        response = client.post(
            "/cards",
            json={"supplier_text": "Электрический чайник"},
        )

    assert response.status_code == 200
    assert response.json()["title"] == "Чайник"
    runner.assert_awaited_once_with("Электрический чайник")


def test_create_card_validation_error(monkeypatch):
    runner = AsyncMock(
        side_effect=CardValidationError(
            "Internal validation error"
        )
    )

    monkeypatch.setattr(cards, "run_pipeline", runner)

    app = FastAPI()
    app.include_router(cards.router)

    with TestClient(app) as client:
        response = client.post(
            "/cards",
            json={"supplier_text": "Электрический чайник"},
        )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "Не удалось получить корректную карточку от LLM"
    }
    assert "Internal validation error" not in response.text
    runner.assert_awaited_once_with("Электрический чайник")
