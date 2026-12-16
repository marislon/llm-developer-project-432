import hashlib
from pathlib import Path
from uuid import uuid4

from app.core.db import connection
from app.parsers.chunker import chunk_blocks
from app.parsers.docx import parse_docx
from app.parsers.normalizer import normalize
from app.parsers.pdf import parse_pdf
from app.parsers.xlsx import parse_xlsx
from app.repositories.documents import update_document_status
from app.repositories.fragments import create_fragment
from app.services.chunking import create_text_chunks
from app.services.normalizer import normalize_text


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _parse(content: bytes, kind: str):
    parsers = {"pdf": parse_pdf, "docx": parse_docx, "xlsx": parse_xlsx}
    if kind not in parsers:
        raise ValueError(f"Неподдерживаемый формат документа: {kind}")
    return parsers[kind](content)


def parse_document(file_path: str):
    path = Path(file_path)
    return _parse(path.read_bytes(), path.suffix.lower().lstrip("."))


def parse_to_chunks(content: bytes, kind: str, doc_id: str) -> list[dict]:
    return chunk_blocks(normalize(_parse(content, kind)), doc_id)


def prepare_text(text: str) -> str:
    return normalize_text(text)

def prepare_chunks(
    text: str,
    document_id: str,
    page: int,
    section: str,
    start_index: int = 0,
):
    normalized_text = prepare_text(text)

    return create_text_chunks(
        text=normalized_text,
        document_id=document_id,
        page=page,
        section=section,
        start_index=start_index,
    )
def save_chunks(conn, chunks):
    for ordinal, chunk in enumerate(chunks):
        metadata = chunk["metadata"]
        create_fragment(
            conn=conn,
            fragment_id=str(uuid4()),
            document_id=metadata["doc_id"],
            ord=ordinal,
            page=metadata["page"],
            section=metadata["section"],
            text=chunk["text"],
            article=metadata.get("articul"),
            brand=metadata.get("brand"),
            metadata=metadata,
        )


def process_document(document_id: str, file_path: str):
    with connection() as conn:
        update_document_status(conn, document_id, "parsing")
    try:
        path = Path(file_path)
        all_chunks = parse_to_chunks(
            path.read_bytes(), path.suffix.lower().lstrip("."), document_id
        )
        if not all_chunks:
            raise ValueError("Документ не содержит фрагментов")
    except Exception as exc: # noqa: BLE001
        with connection() as conn:
            update_document_status(conn, document_id, "rejected", error=str(exc))
        return 0
    with connection() as conn:
        save_chunks(conn, all_chunks)
        update_document_status(conn, document_id, "embedding")
    return len(all_chunks)
