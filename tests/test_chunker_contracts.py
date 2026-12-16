from pathlib import Path

import pytest

from app.parsers import Block
from app.parsers.chunker import chunk_blocks
from app.parsers.normalizer import clean_text, normalize
from app.parsers.pdf import PdfNoTextLayer, parse_pdf
from app.parsers.xlsx import parse_xlsx
from app.services.chunking import split_text


def test_clean_text():
    assert clean_text(" мощ-\nность  ﬁ ") == "мощность fi"


def test_normalize_two_pages():
    blocks = [Block("text", f"Header\nUnique {i}\nBody {i}\nFooter", i)
              for i in (1, 2)]
    assert [b.content for b in normalize(blocks)] == [
        "Unique 1\nBody 1", "Unique 2\nBody 2"
    ]
    assert normalize(blocks[:1])[0].content == blocks[0].content


def test_long_word_progress():
    text = "prefix " + "x" * 1200
    parts = split_text(text)
    assert 2 < len(parts) < 10
    assert all(len(part) <= 500 for part in parts)


def test_overlap():
    parts = split_text("x" * 1200)
    assert [len(part) for part in parts] == [500, 500, 300]


def test_table_row_metadata():
    blocks = [Block("table", "", 1, "spec", [
        ["Артикул", "Бренд", "Описание"], ["A-1", "Brand", "x" * 900]
    ])]
    chunks = chunk_blocks(normalize(blocks), "doc")
    assert len(chunks) == 1
    assert chunks[0]["text"].startswith("A-1: ")
    assert "x" * 900 in chunks[0]["text"]
    assert chunks[0]["metadata"] == {
        "doc_id": "doc", "page": 1, "section": "spec",
        "articul": "A-1", "brand": "Brand",
    }


def test_real_specification():
    blocks = parse_xlsx(Path("data/kettle_spec.xlsx").read_bytes())
    chunks = chunk_blocks(normalize(blocks), "spec")
    assert any(c["metadata"]["articul"] == "KTL-1700" for c in chunks)
    assert all(c["metadata"]["brand"] for c in chunks)


def test_real_pdf_header():
    blocks = parse_pdf(Path("data/blender_passport.pdf").read_bytes())
    chunks = chunk_blocks(normalize(blocks), "pdf")
    assert {c["metadata"]["page"] for c in chunks} == {1, 2}
    assert all("supplies@technodom.example" not in c["text"] for c in chunks)


def test_parse_to_chunks():
    from app.services.documents import parse_to_chunks

    for name in ("blender_passport.pdf", "blender_kp.docx", "kettle_spec.xlsx"):
        path = Path("data") / name
        chunks = parse_to_chunks(path.read_bytes(), path.suffix[1:], "doc")
        assert chunks
        assert all(c["metadata"]["doc_id"] == "doc" for c in chunks)
    with pytest.raises(PdfNoTextLayer):
        parse_to_chunks(Path("data/boiler_scan.pdf").read_bytes(), "pdf", "scan")
