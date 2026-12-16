"""Text context contract for RAG sources."""

import re

from app.security.pii import mask_pii

_HEADER = re.compile(r'^\[([^\s\[\]|]+)\s*\| filename: .*? \| page: .*? \| section: .*?\]$', re.MULTILINE)


def _field(value: object) -> str:
    if value is None or value == "":
        return "-"
    return mask_pii(" ".join(str(value).split())).masked_text


def build_context(chunks: list[dict], *, max_chars: int = 6000) -> str:
    blocks: list[str] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    size = 0
    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        if not re.fullmatch(r"[^\s\[\]|]+", chunk_id):
            continue
        text = mask_pii(chunk["text"]).masked_text.strip()
        normalized = " ".join(text.split())
        if not normalized or chunk_id in seen_ids or normalized in seen_texts:
            continue
        metadata = chunk.get("metadata") or {}
        header = (
            f"[{chunk_id} | filename: {_field(chunk.get('filename'))}"
            f" | page: {_field(metadata.get('page'))}"
            f" | section: {_field(metadata.get('section'))}]"
        )
        # Document text must not introduce counterfeit source headers.
        text = re.sub(r"(?m)^\[", "［", text)
        block = f"{header}\n{text}"
        additional = len(block) + (2 if blocks else 0)
        if size + additional > max_chars:
            continue
        blocks.append(block)
        seen_ids.add(chunk_id)
        seen_texts.add(normalized)
        size += additional
    return "\n\n".join(blocks)


def context_chunk_ids(context: str) -> set[str]:
    return set(_HEADER.findall(context))
