import hashlib
import shutil
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from psycopg.errors import UniqueViolation

from app.core.db import connection
from app.parsers.chunker import chunk_blocks
from app.parsers.docx import parse_docx
from app.parsers.normalizer import normalize
from app.parsers.pdf import parse_pdf
from app.parsers.xlsx import parse_xlsx
from app.repositories import documents as documents_repo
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

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx"}
MAX_FILE_SIZE = 20 * 1024 * 1024


class DocumentUploadError(ValueError):
    """Ошибка проверки загружаемого документа."""


def validate_extension(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def validate_file_size(size: int) -> bool:
    return 0 < size <= MAX_FILE_SIZE


def store_document(
    filename: str,
    file: BinaryIO,
    upload_dir: Path,
) -> dict:
    """Проверить и сохранить загружаемый документ."""
    if not validate_extension(filename):
        raise DocumentUploadError(
            "Недопустимое расширение файла"
        )

    file.seek(0, 2)
    size = file.tell()
    file.seek(0)

    if not validate_file_size(size):
        raise DocumentUploadError(
            "Файл пустой или превышает допустимый размер"
        )

    sha256 = hashlib.sha256()

    for chunk in iter(lambda: file.read(8192), b""):
        sha256.update(chunk)

    file_hash = sha256.hexdigest()
    file.seek(0)

    with connection() as conn:
        existing_id = documents_repo.get_document_by_hash(
            conn, file_hash
        )

    if existing_id is not None:
        return {
            "document_id": existing_id,
            "status": "existing",
        }

    document_id = str(uuid4())
    extension = Path(filename).suffix.lower()
    file_path = upload_dir / f"{document_id}{extension}"

    with file_path.open("wb") as destination:
        shutil.copyfileobj(file, destination)

    try:
        with connection() as conn:
            documents_repo.create_document(
                conn,
                document_id=document_id,
                filename=filename,
                ext=extension,
                size_bytes=size,
                sha256=file_hash,
                storage_path=str(file_path),
            )
            conn.commit()

    except UniqueViolation:
        with connection() as conn:
            existing_id = documents_repo.get_document_by_hash(
                conn, file_hash
            )

        if existing_id is None:
            raise

        file_path.unlink(missing_ok=True)

        return {
            "document_id": existing_id,
            "status": "existing",
        }

    return {
        "document_id": document_id,
        "status": "new",
        "file_path": str(file_path),
    }
