from pathlib import Path

import pytest

from app.parsers.docx import parse_docx
from app.parsers.pdf import PdfNoTextLayer, parse_pdf
from app.parsers.xlsx import parse_xlsx


def test_pdf_bytes():
    blocks = parse_pdf(Path("data/blender_passport.pdf").read_bytes())
    assert {block.page for block in blocks} == {1, 2}
    assert all(block.kind == "text" and block.section for block in blocks)
    assert any(block.content.strip() for block in blocks)


def test_scanned_pdf_bytes():
    with pytest.raises(PdfNoTextLayer):
        parse_pdf(Path("data/boiler_scan.pdf").read_bytes())



def test_docx_table_rows():
    from io import BytesIO

    from docx import Document

    data = Path("data/blender_kp.docx").read_bytes()
    document = Document(BytesIO(data))

    blocks = parse_docx(data)
    tables = [block for block in blocks if block.kind == "table"]

    expected_tables = []

    for table in document.tables:
        rows = [
            [cell.text.strip() for cell in row.cells]
            for row in table.rows
        ]
        if not rows:
            continue

        expected_rows = [rows[0]] + [
            row for row in rows[1:] if any(row)
        ]

        if len(expected_rows) > 1:
            expected_tables.append(expected_rows)

    assert tables
    assert len(tables) == len(expected_tables)

    for block, expected_rows in zip(tables, expected_tables):
        assert block.rows == expected_rows
        assert block.section

    assert any("BLD-800" in block.content for block in tables)

def test_xlsx_table_rows():
    blocks = parse_xlsx(Path("data/kettle_spec.xlsx").read_bytes())
    assert blocks
    assert all(block.kind == "table" and block.section for block in blocks)
    assert all(len(block.rows) == 2 for block in blocks)
    assert all(len(block.rows[0]) == len(block.rows[1]) for block in blocks)
