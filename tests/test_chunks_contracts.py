import uuid

import psycopg
import pytest

from app.core.config import settings
from app.repositories import chunks
from app.repositories.fragments import create_fragment, update_embeddings


@pytest.fixture
def search_document():
    document_id = str(uuid.uuid4())

    with psycopg.connect(settings.database_url) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, filename, kind, size_bytes,
                content_hash, storage_path, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                document_id,
                "test_search.docx",
                "docx",
                100,
                uuid.uuid4().hex,
                "data/test_search.docx",
                "indexed",
            ),
        )

        try:
            yield conn, document_id
        finally:
            conn.rollback()


@pytest.fixture
def contract_data(search_document, monkeypatch):
    conn, doc_id = search_document
    ids = []
    for ordinal, (text, vector) in enumerate([
        ("Мощность двигателя", [1.0, 0.0]),
        ("Чайник чайник", [0.8, 0.6]),
        ("Чайник из стали", [0.0, 1.0]),
    ]):
        chunk_id = str(uuid.uuid4())
        ids.append(chunk_id)
        create_fragment(conn, chunk_id, doc_id, ordinal, 1, "Тест", text)
        update_embeddings(conn, [(chunk_id, vector + [0.0] * 766)])
    monkeypatch.setattr(chunks, "embed_query", lambda _: [1.0, 0.0] + [0.0] * 766)
    return conn, doc_id, ids


def test_vector_contract(contract_data):
    conn, doc_id, ids = contract_data
    rows = chunks.search_vector(conn, "чайник", doc_ids=[doc_id], threshold=0.9)
    assert len(rows) == 1
    assert set(rows[0]) == {"chunk_id", "text", "metadata", "score"}
    assert rows[0]["chunk_id"] == ids[0]
    assert rows[0]["metadata"]["doc_id"] == doc_id
    assert rows[0]["score"] == pytest.approx(1.0)


def test_fts_contract(contract_data):
    conn, doc_id, ids = contract_data
    rows = chunks.search_fts(conn, "чайники", doc_ids=[doc_id])
    assert {row["chunk_id"] for row in rows} == set(ids[1:])


def test_hybrid_contract(contract_data):
    conn, doc_id, ids = contract_data
    rows = chunks.search_hybrid(conn, "чайник", doc_ids=[doc_id], threshold=0.5)
    assert {row["chunk_id"] for row in rows} == set(ids)
    assert rows[0]["chunk_id"] == ids[1]
    assert rows[0]["score"] == pytest.approx(1 / 62 + 1 / 61)


@pytest.mark.parametrize("search", [chunks.search_vector, chunks.search_fts, chunks.search_hybrid])
def test_missing_document(contract_data, search):
    conn, _, _ = contract_data
    assert search(conn, "чайник", doc_ids=[str(uuid.uuid4())]) == []


def test_get_chunks_by_ids(contract_data):
    conn, doc_id, ids = contract_data
    rows = chunks.get_chunks_by_ids(conn, [ids[0], ids[0], ids[1], str(uuid.uuid4())])
    assert set(rows) == {ids[0], ids[1]}
    assert rows[ids[0]]["chunk_id"] == ids[0]
    assert rows[ids[0]]["text"] == "Мощность двигателя"
    assert rows[ids[0]]["metadata"]["doc_id"] == doc_id
    assert rows[ids[0]]["filename"] == "test_search.docx"


def test_get_chunks_by_ids_empty():
    assert chunks.get_chunks_by_ids(None, []) == {}
