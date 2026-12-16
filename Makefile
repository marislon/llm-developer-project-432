.PHONY: help setup infra api worker temporal temporal-worker evaluate

help:
	@echo "make infra           - поднять postgres + temporal (docker compose)"
	@echo "make api             - FastAPI на :8000"
	@echo "make worker          - Temporal-воркер"
	@echo "make temporal        - temporal dev server на :7233, UI :8233"
	@echo "make temporal-worker - temporal-воркер (workflow + activities)"
	@echo "make evaluate        - оценка качества на основном наборе"
	@echo "make evaluate FULL=1 - оценка качества на полном наборе"
	@echo "make setup           - Install project dependencies"
setup:
	uv sync --locked
	uv run --locked python -m app.core.migrate
infra:
	docker compose up -d

api:
	uvicorn app.main:app --reload --port 8000

worker: temporal-worker

temporal:
	temporal server start-dev

temporal-worker:
	uv run --locked python -m app.temporal_worker

evaluate:
	uv run python -m scripts.evaluate $(if $(filter 1,$(FULL)),--full,)