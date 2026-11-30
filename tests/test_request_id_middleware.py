from contextlib import asynccontextmanager
from uuid import UUID

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from starlette.responses import Response
from structlog.contextvars import (
    bind_contextvars,
    get_contextvars,
    reset_contextvars,
)

from app.main import app, request_id_middleware


@pytest.fixture
def anyio_backend():
    return "asyncio"

@pytest.fixture
def client():
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def test_lifespan(app):
        yield

    app.router.lifespan_context = test_lifespan

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.router.lifespan_context = original_lifespan


def test_request_id_header(client):
    response = client.get("/health")

    assert response.status_code == 200

    request_id = response.headers["X-Request-ID"]

    assert UUID(request_id).version == 4


def test_request_id_is_unique(client):
    first_response = client.get("/health")
    second_response = client.get("/health")

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    assert (
        first_response.headers["X-Request-ID"]
        != second_response.headers["X-Request-ID"]
    )


@pytest.mark.anyio
async def test_request_id_in_context():
    request = Request({"type": "http"})

    async def call_next(request):
        request_id = get_contextvars()["request_id"]

        assert request.state.request_id == request_id

        return Response(content=request_id)

    response = await request_id_middleware(
        request, call_next
    )

    assert (
        response.headers["X-Request-ID"]
        == response.body.decode()
    )


@pytest.mark.anyio
async def test_request_id_context_reset():
    tokens = bind_contextvars(
        request_id="previous-request"
    )

    try:
        request = Request({"type": "http"})

        async def call_next(request):
            assert (
                get_contextvars()["request_id"]
                != "previous-request"
            )

            return Response()

        await request_id_middleware(
            request, call_next
        )

        assert (
            get_contextvars()["request_id"]
            == "previous-request"
        )
    finally:
        reset_contextvars(**tokens)
