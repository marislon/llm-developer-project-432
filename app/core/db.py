from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

import psycopg
from psycopg_pool import ConnectionPool

from app.core.config import settings

_db_pool: ConnectionPool | None = None
_pool_lock = Lock()


def pool() -> ConnectionPool:
    global _db_pool
    with _pool_lock:
        if _db_pool is None or _db_pool.closed:
            new_pool = ConnectionPool(
                conninfo=settings.database_url,
                min_size=1,
                max_size=5,
                open=False,
                kwargs={"autocommit": True},
            )
            new_pool.open()
            _db_pool = new_pool
        return _db_pool


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    with pool().connection() as conn:
        yield conn

_schema = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE,
    status      TEXT NOT NULL DEFAULT 'pending',
    payload     JSONB NOT NULL,
    result      JSONB,
    attempts    INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    conn.execute(_schema)
    return conn
