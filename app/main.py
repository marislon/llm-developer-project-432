from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from structlog.contextvars import bind_contextvars, reset_contextvars

from app.core.db import pool
from app.core.logging import setup_logging
from app.routers import cards, documents, health, jobs, workflows


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()

    db_pool = pool()
    db_pool.open()
    try:
        db_pool.wait()
        yield
    finally:
        db_pool.close()


app = FastAPI(title="card-pipeline", lifespan=lifespan)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = str(uuid4())
    request.state.request_id = request_id

    tokens = bind_contextvars(request_id=request_id)

    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        reset_contextvars(**tokens)


app.include_router(cards.router)
app.include_router(documents.router)
app.include_router(jobs.router)
app.include_router(workflows.router)
app.include_router(health.router)
