from app.parsers import Block
from app.services.chunking import split_text

_ARTICLE_HEADERS = {"артикул", "articul", "article", "sku"}
_BRAND_HEADERS = {"бренд", "brand", "торговая марка"}


def chunk_blocks(blocks: list[Block], doc_id: str) -> list[dict]:
    chunks = []
    for block in blocks:
        metadata = {
            "doc_id": doc_id,
            "page": block.page,
            "section": block.section or "document",
        }
        if block.kind == "table" and len(block.rows) >= 2:
            headers = block.rows[0]
            for row in block.rows[1:]:
                fields = []
                row_metadata = metadata.copy()
                for header, value in zip(headers, row):
                    if not header or not value:
                        continue
                    key = header.strip().casefold()
                    if key in _ARTICLE_HEADERS:
                        row_metadata["articul"] = value
                    else:
                        fields.append(f"{header}: {value}")
                    if key in _BRAND_HEADERS:
                        row_metadata["brand"] = value
                text = "; ".join(fields)
                if article := row_metadata.get("articul"):
                    text = f"{article}: {text}" if text else article
                if text:
                    chunks.append({"text": text, "metadata": row_metadata})
        else:
            parts = ([block.content] if block.kind == "table"
                     else split_text(block.content))
            chunks.extend(
                {"text": part, "metadata": metadata.copy()}
                for part in parts if part.strip()
            )
    return chunks
