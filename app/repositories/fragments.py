from dataclasses import dataclass

import psycopg
from psycopg.types.json import Jsonb

from app.core.config import settings


@dataclass(frozen=True)
class SearchFilters:
    document_id: str | None = None
    page: int | None = None
    section: str | None = None
    article: str | None = None
    brand: str | None = None
    document_ids: list[str] | None = None

def build_filter_conditions(
    filters: SearchFilters | None,
) -> tuple[str, list]:
    if filters is None:
        return "", []

    conditions = []
    params = []

    columns = {
        "document_id": "doc_id",
        "page": "(metadata->>'page')::integer",
        "section": "metadata->>'section'",
        "article": "metadata->>'articul'",
        "brand": "metadata->>'brand'",
    }
    for field, column in columns.items():
        value = getattr(filters, field)

        if value is not None:
            conditions.append(f"AND {column} = %s")
            params.append(value)
    if filters.document_ids is not None:
        conditions.append("AND doc_id = ANY(%s)")
        params.append(filters.document_ids)
    return " ".join(conditions), params

def create_fragment(
    conn: psycopg.Connection,
    fragment_id: str,
    document_id: str,
    ord: int,
    page: int,
    section: str,
    text: str,
    article: str | None = None,
    brand: str | None = None,
    metadata: dict | None = None,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chunks (id, doc_id, ordinal, text, metadata)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                fragment_id,
                document_id,
                ord,
                text,
                Jsonb({
                    **(metadata or {}),
                    "doc_id": document_id,
                    "page": page,
                    "section": section,
                    **({"articul": article} if article is not None else {}),
                    **({"brand": brand} if brand is not None else {}),
                }),
            ),
        )
def update_embeddings(
    conn: psycopg.Connection,
    embeddings: list[tuple[str, list[float]]],
) -> None:
    if not embeddings:
        return

    with conn.cursor() as cur:
        cur.executemany(
            """
            UPDATE chunks
            SET embedding = %s::vector
            WHERE id = %s
            """,
            [
                (str(vector), fragment_id)
                for fragment_id, vector in embeddings
            ],
        )

def search_by_vector(
    conn: psycopg.Connection,
    query_embedding: list[float],
    limit: int = 10,
    similarity_threshold: float | None = None,
    filters: SearchFilters | None = None,
) -> list[dict]:
    if similarity_threshold is None:
        similarity_threshold = settings.search_similarity_threshold

    filter_sql, filter_params = build_filter_conditions(filters)

    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(
            f"""
            SELECT
                id,
                doc_id AS document_id,
                ordinal AS ord,
                (metadata->>'page')::integer AS page,
                COALESCE(metadata->>'section', '') AS section,
                metadata->>'articul' AS article,
                metadata->>'brand' AS brand,
                text,
                metadata,
                1 - (embedding <=> %s::vector) AS score
            FROM chunks
            WHERE embedding IS NOT NULL
                AND 1 - (embedding <=> %s::vector) >= %s
                {filter_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (
                str(query_embedding),
                str(query_embedding),
                similarity_threshold,
                *filter_params,
                str(query_embedding),
                limit,
            ),
        )

        return cur.fetchall()

def search_by_text(
    conn: psycopg.Connection,
    query: str,
    limit: int = 10,
    filters: SearchFilters | None = None,
) -> list[dict]:
    filter_sql, filter_params = build_filter_conditions(filters)

    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(
            f"""
            SELECT
                id,
                doc_id AS document_id,
                ordinal AS ord,
                (metadata->>'page')::integer AS page,
                COALESCE(metadata->>'section', '') AS section,
                metadata->>'articul' AS article,
                metadata->>'brand' AS brand,
                text,
                metadata,
                ts_rank(
                    search_vector,
                    plainto_tsquery('russian', %s)
                ) AS score
            FROM chunks
            WHERE search_vector @@ plainto_tsquery('russian', %s)
                {filter_sql}
            ORDER BY score DESC, id
            LIMIT %s
            """,
            (query, query, *filter_params, limit),
        )

        return cur.fetchall()

def search_hybrid(
    conn: psycopg.Connection,
    query: str,
    query_embedding: list[float],
    limit: int = 10,
    rrf_k: int = 60,
    similarity_threshold: float | None = None,
    filters: SearchFilters | None = None,
) -> list[dict]:
    if similarity_threshold is None:
        similarity_threshold = settings.search_similarity_threshold

    filter_sql, filter_params = build_filter_conditions(filters)

    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(
            f"""
            WITH vector_results AS (
                SELECT
                    id,
                    ROW_NUMBER() OVER (
                        ORDER BY embedding <=> %s::vector
                    ) AS rank
                FROM chunks
                WHERE embedding IS NOT NULL
                    AND 1 - (embedding <=> %s::vector) >= %s
                    {filter_sql}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            ),
            text_results AS (
                SELECT
                    id,
                    ROW_NUMBER() OVER (
                        ORDER BY ts_rank(
                            search_vector,
                            plainto_tsquery('russian', %s)
                        ) DESC, id
                    ) AS rank
                FROM chunks
                WHERE search_vector @@ plainto_tsquery('russian', %s)
                    {filter_sql}
                ORDER BY rank
                LIMIT %s
            ),
            fused AS (
                SELECT
                    COALESCE(v.id, t.id) AS id,
                    COALESCE(1.0 / (%s + v.rank), 0)
                    + COALESCE(1.0 / (%s + t.rank), 0) AS score
                FROM vector_results v
                FULL OUTER JOIN text_results t ON v.id = t.id
            )
            SELECT
                f.id,
                f.doc_id AS document_id,
                f.ordinal AS ord,
                (f.metadata->>'page')::integer AS page,
                COALESCE(f.metadata->>'section', '') AS section,
                f.metadata->>'articul' AS article,
                f.metadata->>'brand' AS brand,
                f.text,
                f.metadata,
                fused.score
            FROM fused
            JOIN chunks f ON f.id = fused.id
            ORDER BY fused.score DESC, f.id
            LIMIT %s
            """,
            (
                str(query_embedding),
                str(query_embedding),
                similarity_threshold,
                *filter_params,
                str(query_embedding),
                limit,
                query,
                query,
                *filter_params,
                limit,
                rrf_k,
                rrf_k,
                limit,
            ),
        )

        return cur.fetchall()

def get_fragments_without_embeddings(
    conn: psycopg.Connection,
    limit: int = 32,
) -> list[dict]:
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(
            """
            SELECT id, text
            FROM chunks
            WHERE embedding IS NULL
            ORDER BY id
            LIMIT %s
            """,
            (limit,),
        )

        return cur.fetchall()

def get_document_fragments_without_embeddings(
    conn: psycopg.Connection,
    document_id: str,
    limit: int = 32,
) -> list[dict]:
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(
            """
            SELECT id, text
            FROM chunks
            WHERE doc_id = %s
                AND embedding IS NULL
            ORDER BY ordinal
            LIMIT %s
            """,
            (document_id, limit),
        )

        return cur.fetchall()

def get_existing_fragment_ids(
    conn: psycopg.Connection,
    fragment_ids: list[str],
) -> set[str]:
    """Получить идентификаторы существующих фрагментов."""
    if not fragment_ids:
        return set()

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id
            FROM chunks
            WHERE id = ANY(%s)
            """,
            (fragment_ids,),
        )

        return {row[0] for row in cur.fetchall()}

def get_fragments_by_ids(
    conn: psycopg.Connection,
    fragment_ids: list[str],
) -> list[dict]:
    """Получить данные фрагментов по их идентификаторам."""
    if not fragment_ids:
        return []

    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(
            """
            SELECT id, doc_id AS document_id, (metadata->>'page')::integer AS page, text
            FROM chunks
            WHERE id = ANY(%s)
            """,
            (fragment_ids,),
        )

        return cur.fetchall()
