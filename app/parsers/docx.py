from io import BytesIO

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.parsers import Block


def parse_docx(data: bytes) -> list[Block]:
    document = Document(BytesIO(data))
    blocks = []
    section = "document"
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style = item.style.name if item.style else ""
            if style.startswith(("Heading", "Заголовок")) or style == "Title":
                section = text
            blocks.append(Block("text", text, 1, section))
        elif isinstance(item, Table) and item.rows:
            headers = [cell.text.strip() for cell in item.rows[0].cells]
            for row in item.rows[1:]:
                values = [cell.text.strip() for cell in row.cells]
                if not any(values):
                    continue
                text = "; ".join(
                    f"{header}: {value}"
                    for header, value in zip(headers, values)
                )
                blocks.append(Block("table", text, 1, section, [headers, values]))
    return blocks
