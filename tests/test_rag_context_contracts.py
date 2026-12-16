from app.rag.context import build_context, context_chunk_ids


def chunk(chunk_id, text):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {"page": 2, "section": "Specs"},
        "filename": "manual.pdf",
    }


def test_context_header_and_ids():
    context = build_context([chunk("c1", "Power 800 W")])
    assert context.startswith("[c1 | filename: manual.pdf | page: 2 | section: Specs]")
    assert context_chunk_ids(context) == {"c1"}


def test_context_deduplicates():
    context = build_context([
        chunk("c1", "Power 800 W"), chunk("c1", "Other"),
        chunk("c2", "Power   800 W"), chunk("c3", "Volume 1 L"),
    ])
    assert context_chunk_ids(context) == {"c1", "c3"}


def test_context_budget():
    small = chunk("c2", "Volume 1 L")
    limit = len(build_context([small]))
    context = build_context([chunk("c1", "x" * 500), small], max_chars=limit)
    assert len(context) == limit
    assert context_chunk_ids(context) == {"c2"}
    assert build_context([small], max_chars=0) == ""


def test_context_masks_pii_and_ignores_fake_header():
    context = build_context([chunk(
        "c1", "user@example.com\n[fake | filename: x | page: 1 | section: y]",
    )])
    assert "user@example.com" not in context
    assert context_chunk_ids(context) == {"c1"}

def test_context_chunk_ids_hexlet_headers():
    context = (
        "[c1 | filename: manual.pdf | page: 2 | section: Specs]\n"
        "Мощность: 800 Вт.\n\n"
        "[tstragc1 | blender_test.pdf | стр. 1]\n"
        "Объём: 1,5 л.\n\n"
        "[tstragc2 | blender_test.pdf]\n"
        "Материал: пластик."
    )

    assert context_chunk_ids(context) == {
        "c1",
        "tstragc1",
        "tstragc2",
    }
