import asyncio
from unittest.mock import Mock, patch

import pytest

from app.services.retrieval import (
    build_search_query,
    retrieve_context,
    retrieve_context_async,
    retrieve_fragments,
)


def test_query_from_product_hint():
    conn = Mock()

    result = build_search_query(
        conn,
        document_ids=["doc-1"],
        product_hint="  Электрический чайник  ",
    )

    assert result == "Электрический чайник"


def test_query_from_document_titles():
    conn = Mock()

    with patch(
        "app.services.retrieval.get_document"
    ) as mock_get_document:
        mock_get_document.side_effect = [
            {"filename": "blender_kp.docx"},
            {"filename": "blender-passport.pdf"},
        ]

        result = build_search_query(
            conn,
            document_ids=["doc-1", "doc-2"],
        )

    assert result == "blender kp blender passport"


def test_query_missing_document():
    conn = Mock()

    with patch(
        "app.services.retrieval.get_document",
        return_value=None,
    ), pytest.raises(ValueError, match="Документ не найден"):
        build_search_query(conn, ["doc-1"])

def test_retrieve_context():
    conn = Mock()
    document_ids = ["doc-1", "doc-2"]
    query_vector = [1.0] + [0.0] * 767

    fragments = [
        {
            "id": "frag-1",
            "document_id": "doc-1",
            "ord": 0,
            "text": "Мощность чайника 2200 Вт",
        }
    ]

    with (
        patch(
            "app.services.retrieval.embed_query",
            return_value=query_vector,
        ) as mock_embed,
        patch(
            "app.services.retrieval.search_hybrid",
            return_value=fragments,
        ) as mock_search,
    ):
        result = retrieve_context(
            conn,
            document_ids=document_ids,
            product_hint="Чайник",
        )

    mock_embed.assert_called_once_with("Чайник")
    mock_search.assert_called_once()

    kwargs = mock_search.call_args.kwargs

    assert kwargs["query"] == "Чайник"
    assert kwargs["query_embedding"] == query_vector
    assert kwargs["filters"].document_ids == document_ids
    assert kwargs["limit"] == 10
    assert kwargs["similarity_threshold"] == 0.25

    assert result.fragment_ids == ["frag-1"]
    assert "Мощность чайника 2200 Вт" in result.text
    assert result.size == len(result.text)

def test_query_masks_phone_from_product_hint():
    conn = Mock()

    result = build_search_query(
        conn,
        document_ids=["doc-1"],
        product_hint="Чайник +375291234567",
    )

    assert result == "Чайник [PHONE_1]"


def test_query_masks_email_from_product_hint():
    conn = Mock()

    result = build_search_query(
        conn,
        document_ids=["doc-1"],
        product_hint="Чайник sales@example.com",
    )

    assert result == "Чайник [EMAIL_1]"

def test_query_masks_phone_from_document_title():
    conn = Mock()

    with patch(
        "app.services.retrieval.get_document",
        return_value={
            "filename": "blender_+375291234567.pdf",
        },
    ):
        result = build_search_query(
            conn,
            document_ids=["doc-1"],
        )

    assert result == "blender [PHONE_1]"


def test_query_masks_email_from_document_title():
    conn = Mock()

    with patch(
        "app.services.retrieval.get_document",
        return_value={
            "filename": "sales_manager@example.com.pdf",
        },
    ):
        result = build_search_query(
            conn,
            document_ids=["doc-1"],
        )

    assert result == "[EMAIL_1]"

def test_retrieve_context_uses_masked_query():
    conn = Mock()
    query_vector = [1.0] + [0.0] * 767

    fragments = [
        {
            "id": "frag-1",
            "document_id": "doc-1",
            "ord": 0,
            "text": "Мощность чайника 2200 Вт",
        }
    ]

    with (
        patch(
            "app.services.retrieval.embed_query",
            return_value=query_vector,
        ) as mock_embed,
        patch(
            "app.services.retrieval.search_hybrid",
            return_value=fragments,
        ) as mock_search,
    ):
        result = retrieve_context(
            conn,
            document_ids=["doc-1"],
            product_hint=(
                "Чайник +375291234567 sales@example.com"
            ),
        )

    expected_query = "Чайник [PHONE_1] [EMAIL_1]"

    mock_embed.assert_called_once_with(expected_query)
    mock_search.assert_called_once()

    assert mock_search.call_args.kwargs["query"] == expected_query
    assert result.fragment_ids == ["frag-1"]

def test_query_numbers_pii_across_document_titles():
    conn = Mock()

    with patch(
        "app.services.retrieval.get_document"
    ) as mock_get_document:
        mock_get_document.side_effect = [
            {"filename": "blender_+375291234567.pdf"},
            {"filename": "passport_+375331234567.pdf"},
        ]

        result = build_search_query(
            conn,
            document_ids=["doc-1", "doc-2"],
        )

    assert result == "blender [PHONE_1] passport [PHONE_2]"

def test_retrieve_fragments():
    conn = Mock()
    document_ids = ["doc-1", "doc-2"]
    query_vector = [1.0] + [0.0] * 767

    fragments = [
        {
            "id": "frag-1",
            "document_id": "doc-1",
            "ord": 0,
            "text": "Мощность чайника 2200 Вт",
        },
        {
            "id": "frag-2",
            "document_id": "doc-2",
            "ord": 0,
            "text": "Объём чайника 1,7 л",
        },
    ]

    with (
        patch(
            "app.services.retrieval.embed_query",
            return_value=query_vector,
        ) as mock_embed,
        patch(
            "app.services.retrieval.search_hybrid",
            return_value=fragments,
        ) as mock_search,
        patch(
            "app.services.retrieval.build_context",
        ) as mock_build_context,
    ):
        result = retrieve_fragments(
            conn,
            document_ids=document_ids,
            product_hint="Чайник +375291234567",
            limit=5,
            similarity_threshold=0.4,
        )

    mock_embed.assert_called_once_with(
        "Чайник [PHONE_1]"
    )

    mock_search.assert_called_once()

    kwargs = mock_search.call_args.kwargs

    assert kwargs["query"] == "Чайник [PHONE_1]"
    assert kwargs["query_embedding"] == query_vector
    assert kwargs["filters"].document_ids == document_ids
    assert kwargs["limit"] == 5
    assert kwargs["similarity_threshold"] == 0.4

    mock_build_context.assert_not_called()

    assert result == fragments


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_retrieve_context_async_preserves_event_loop():
    from app.services import retrieval

    caller_loop = asyncio.get_running_loop()
    original_guard_context = retrieval.guard_context
    observed_loops = []

    fragments = [
        {
            "id": "frag-1",
            "document_id": "doc-1",
            "ord": 0,
            "text": "Мощность чайника 2200 Вт",
        }
    ]

    async def tracked_guard_context(*args, **kwargs):
        observed_loops.append(asyncio.get_running_loop())
        return await original_guard_context(*args, **kwargs)

    with (
        patch(
            "app.services.retrieval.retrieve_fragments",
            return_value=fragments,
        ),
        patch(
            "app.services.retrieval.guard_context",
            side_effect=tracked_guard_context,
        ),
    ):
        result = await retrieve_context_async(
            Mock(),
            document_ids=["doc-1"],
            product_hint="Чайник",
        )

    assert len(observed_loops) == 1
    assert observed_loops[0] is caller_loop
    assert result.fragment_ids == ["frag-1"]
    assert "Мощность чайника 2200 Вт" in result.text
    assert result.guard_report["context_chunks"] == 1
    assert result.guard_report["blocked"] is False
