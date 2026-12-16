from uuid import uuid4

import psycopg

from app.core.config import settings
from app.repositories.documents import count_fragments
from app.repositories.fragments import SearchFilters, search_by_text


def test_hexlet_document_and_chunk_sql_contract():
    doc_id = f"tstdoc-{uuid4().hex}"
    chunk_id = f"tstc-{uuid4().hex}"
    with psycopg.connect(settings.database_url) as conn:
        try:
            conn.execute(
                """
                INSERT INTO documents (id, filename, content_hash, kind, status)
                VALUES (%s, 'test.pdf', %s, 'pdf', 'indexed')
                """,
                (doc_id, f"hash-{doc_id}"),
            )
            conn.execute(
                """
                INSERT INTO chunks (id, doc_id, ordinal, text, metadata)
                VALUES (%s, %s, 0, 'Мощность 800 Вт',
                        jsonb_build_object('doc_id', %s::text, 'page', 1))
                """,
                (chunk_id, doc_id, doc_id),
            )
            assert count_fragments(conn, doc_id) == 1
            row = conn.execute(
                "SELECT metadata FROM chunks WHERE id = %s", (chunk_id,)
            ).fetchone()
            assert row[0] == {"doc_id": doc_id, "page": 1}
            results = search_by_text(
                conn, "Мощность", filters=SearchFilters(document_id=doc_id, page=1)
            )
            assert len(results) == 1
            assert results[0]["id"] == chunk_id
            assert results[0]["document_id"] == doc_id
            assert results[0]["page"] == 1
        finally:
            conn.rollback()
