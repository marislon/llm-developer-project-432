
import uuid

import psycopg

from app.core.config import settings
from app.repositories.fragments import (
    create_fragment,
    get_existing_fragment_ids,
    get_fragments_by_ids,
)


def test_create_fragment():
    document_id = str(uuid.uuid4())
    fragment_id = str(uuid.uuid4())

    with psycopg.connect(settings.database_url) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, filename, kind, size_bytes, content_hash, storage_path, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                document_id,
                "test_fragment.docx",
                "docx",
                100,
                uuid.uuid4().hex,
                "data/test_fragment.docx",
                "new",
            ),
        )
        try:
            create_fragment(
                conn=conn,
                fragment_id=fragment_id,
                document_id=document_id,
                ord=0,
                page=1,
                section="Технические характеристики",
                text="BL-500: мощность 500 Вт",
                article="BL-500",
                brand="ТехноДом",
            )

            row = conn.execute(
                """
                SELECT doc_id, ordinal, (metadata->>'page')::integer,
                       metadata->>'section', metadata->>'articul',
                       metadata->>'brand', text
                FROM chunks
                WHERE id = %s
                """,
                (fragment_id,),
            ).fetchone()

            assert row == (
                document_id,
                0,
                1,
                "Технические характеристики",
                "BL-500",
                "ТехноДом",
                "BL-500: мощность 500 Вт",
            )
        finally:
            conn.rollback()

def test_get_existing_fragment_ids():
    document_id = str(uuid.uuid4())
    fragment_id_1 = str(uuid.uuid4())
    fragment_id_2 = str(uuid.uuid4())
    fake_id = str(uuid.uuid4())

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
                "test_sources.docx",
                "docx",
                100,
                uuid.uuid4().hex,
                "data/test_sources.docx",
                "new",
            ),
        )

        try:
            for ord_num, fragment_id in enumerate(
                [fragment_id_1, fragment_id_2]
            ):
                create_fragment(
                    conn=conn,
                    fragment_id=fragment_id,
                    document_id=document_id,
                    ord=ord_num,
                    page=1,
                    section="Характеристики",
                    text=f"Фрагмент {ord_num}",
                )

            # Все фрагменты существуют
            assert get_existing_fragment_ids(
                conn, [fragment_id_1, fragment_id_2]
            ) == {fragment_id_1, fragment_id_2}

            # Один фрагмент не существует
            assert get_existing_fragment_ids(
                conn, [fragment_id_1, fake_id]
            ) == {fragment_id_1}

            # Ни один фрагмент не существует
            assert get_existing_fragment_ids(
                conn, [fake_id]
            ) == set()

            # Пустой список
            assert get_existing_fragment_ids(
                conn, []
            ) == set()

        finally:
            conn.rollback()

def test_get_fragments_by_ids():
    document_id = str(uuid.uuid4())
    fragment_id_1 = str(uuid.uuid4())
    fragment_id_2 = str(uuid.uuid4())
    fake_id = str(uuid.uuid4())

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
                "test_citations.pdf",
                "pdf",
                100,
                uuid.uuid4().hex,
                "data/test_citations.pdf",
                "new",
            ),
        )

        try:
            create_fragment(
                conn=conn,
                fragment_id=fragment_id_1,
                document_id=document_id,
                ord=0,
                page=1,
                section="Характеристики",
                text="Мощность: 800 Вт",
            )

            create_fragment(
                conn=conn,
                fragment_id=fragment_id_2,
                document_id=document_id,
                ord=1,
                page=2,
                section="Гарантия",
                text="Гарантия: 24 месяца",
            )

            rows = get_fragments_by_ids(
                conn, [fragment_id_1, fragment_id_2]
            )

            assert len(rows) == 2

            fragments = {row["id"]: row for row in rows}

            assert fragments[fragment_id_1] == {
                "id": fragment_id_1,
                "document_id": document_id,
                "page": 1,
                "text": "Мощность: 800 Вт",
            }

            assert fragments[fragment_id_2] == {
                "id": fragment_id_2,
                "document_id": document_id,
                "page": 2,
                "text": "Гарантия: 24 месяца",
            }

            assert get_fragments_by_ids(
                conn, [fragment_id_1, fake_id]
            ) == [fragments[fragment_id_1]]

            assert get_fragments_by_ids(conn, [fake_id]) == []

            assert get_fragments_by_ids(conn, []) == []

        finally:
            conn.rollback()
