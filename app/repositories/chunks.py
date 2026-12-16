"""Public search contracts using the shared fragment repository."""

from psycopg.rows import dict_row

from app.rag.embedder import embed_query
from app.repositories import fragments


def _results(rows: list[dict]) -> list[dict]:
    return [
        {
            "chunk_id": row["id"],
            "text": row["text"],
            "metadata": row["metadata"],
            "score": float(row["score"]),
        }
        for row in rows
    ]


def search_vector(conn, query: str, *, top_k=None, doc_ids=None, threshold=None) -> list[dict]:
    return _results(fragments.search_by_vector(
        conn, embed_query(query), limit=10 if top_k is None else top_k,
        similarity_threshold=threshold,
        filters=fragments.SearchFilters(document_ids=doc_ids),
    ))


def search_fts(conn, query: str, *, top_k=None, doc_ids=None) -> list[dict]:
    return _results(fragments.search_by_text(
        conn, query, limit=10 if top_k is None else top_k,
        filters=fragments.SearchFilters(document_ids=doc_ids),
    ))


def search_hybrid(conn, query: str, *, top_k=None, doc_ids=None, threshold=None) -> list[dict]:
    return _results(fragments.search_hybrid(
        conn, query, embed_query(query), limit=10 if top_k is None else top_k,
        similarity_threshold=threshold,
        filters=fragments.SearchFilters(document_ids=doc_ids),
    ))


def get_chunks_by_ids(conn, ids: list[str]) -> dict[str, dict]:
    """Return existing chunks and their source metadata, keyed by ID."""
    if not ids:
        return {}

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT c.id AS chunk_id, c.text, c.metadata, d.filename
            FROM chunks AS c
            JOIN documents AS d ON d.id = c.doc_id
            WHERE c.id = ANY(%s)
            """,
            (ids,),
        )
        return {str(row["chunk_id"]): row for row in cur.fetchall()}
