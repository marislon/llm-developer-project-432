import pymupdf

from app.parsers import Block


class PdfNoTextLayer(Exception):
    pass


def parse_pdf(data: bytes) -> list[Block]:
    with pymupdf.open(stream=data, filetype="pdf") as document:
        blocks = [
            Block(kind="text", content=page.get_text("text"),
                  page=number, section="page")
            for number, page in enumerate(document, start=1)
        ]
    if not any(block.content.strip() for block in blocks):
        raise PdfNoTextLayer(
            "PDF не содержит извлекаемого текста (возможно, скан)"
        )
    return blocks
