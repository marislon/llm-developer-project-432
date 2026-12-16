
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
            table_rows = [headers]
            text_rows = []

            for row in item.rows[1:]:
                values = [cell.text.strip() for cell in row.cells]
                if not any(values):
                    continue

                table_rows.append(values)
                text_rows.append(
                    "; ".join(
                        f"{header}: {value}"
                        for header, value in zip(headers, values)
                    )
                )

            if text_rows:
                blocks.append(
                    Block(
                        "table",
                        "\n".join(text_rows),
                        1,
                        section,
                        table_rows,
                    )
                )

    return blocks
