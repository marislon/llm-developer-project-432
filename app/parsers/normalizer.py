from dataclasses import replace

from app.parsers import Block
from app.services.normalizer import (
    find_repeated_lines,
    normalize_text,
    remove_repeated_lines,
)


def clean_text(text: str) -> str:
    return normalize_text(text).strip()


def normalize(blocks: list[Block]) -> list[Block]:
    pages = [block for block in blocks if block.kind == "text"]
    repeated = set()
    # Only page-level blocks: paragraphs in DOCX share a page number.
    if len(pages) > 1 and len({b.page for b in pages}) == len(pages):
        repeated = find_repeated_lines([b.content for b in pages])
    return [
        replace(
            block,
            content=clean_text(
                remove_repeated_lines(block.content, repeated)
                if repeated and block.kind == "text" else block.content
            ),
            rows=[[clean_text(value) for value in row] for row in block.rows],
        )
        for block in blocks
    ]
