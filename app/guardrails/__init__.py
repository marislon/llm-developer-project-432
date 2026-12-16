
"""Публичный интерфейс механизмов защиты LLM-сервиса."""
import json
import re
from dataclasses import asdict, dataclass, field

from app.core.config import settings
from app.guardrails.injection import (
    InjectionVerdict,
    detect_injection_llm,
    detect_injection_regex,
)
from app.guardrails.pii import mask_pii


@dataclass
class ExcludedChunk:
    """Информация о причине исключения фрагмента."""

    chunk_id: str
    reason_code: str
    reason: str
    llm_checked: bool = False
    llm_failed: bool = False


@dataclass
class OutputGuardEvent:
    """Событие выходного контроля безопасности."""

    attempt: int
    stage: str
    code: str
    severity: str
    message: str


@dataclass
class GuardReport:
    """Отчёт о результатах проверки безопасности."""

    masked_pii: int = 0
    suspicious_chunks: list[str] = field(default_factory=list)
    suspicious_chunk_limit: int = field(
        default_factory=lambda: settings.suspicious_chunk_limit
    )

    schema_version: int = 1
    retrieved_chunks: int = 0
    accepted_chunks: int = 0
    context_chunks: int = 0

    excluded_chunks: list[ExcludedChunk] = field(
        default_factory=list
    )
    llm_checks: int = 0
    llm_failures: int = 0

    output_masked_pii: int = 0
    output_events: list[OutputGuardEvent] = field(
        default_factory=list
    )
    blocked: bool = False
    block_reason: str | None = None

    @property
    def needs_review(self) -> bool:
        """Определить необходимость ручной проверки."""
        return (
            len(self.suspicious_chunks)
            > self.suspicious_chunk_limit
        )

    def to_dict(self) -> dict:
        """Преобразовать отчёт в JSON-совместимый словарь."""
        data = asdict(self)
        data["needs_review"] = self.needs_review
        return data

def _register_excluded_chunk(
    report: GuardReport,
    *,
    chunk_id: str,
    reason_code: str,
    reason: str,
    llm_checked: bool = False,
    llm_failed: bool = False,
) -> None:
    """Зарегистрировать исключённый фрагмент."""
    if llm_failed:
        report.llm_failures += 1
    report.suspicious_chunks.append(chunk_id)
    report.excluded_chunks.append(
        ExcludedChunk(
            chunk_id=chunk_id,
            reason_code=reason_code,
            reason=reason,
            llm_checked=llm_checked,
            llm_failed=llm_failed,
        )
    )


async def guard_context(
    chunks: list[dict],
) -> tuple[list[dict], GuardReport]:
    """Проверить и очистить фрагменты контекста."""

    safe_chunks: list[dict] = []
    report = GuardReport(
        retrieved_chunks=len(chunks),
    )

    for index, chunk in enumerate(chunks):
        raw_chunk_id = None

        if isinstance(chunk, dict):
            raw_chunk_id = chunk.get("id")

            if raw_chunk_id is None:
                raw_chunk_id = chunk.get("chunk_id")

        if (
                not isinstance(chunk, dict)
                or raw_chunk_id is None
                or not isinstance(chunk.get("text"), str)
        ):
            _register_excluded_chunk(
                report,
                chunk_id=f"invalid_chunk_{index}",
                reason_code="INVALID_CHUNK",
                reason="Некорректная структура фрагмента",
            )
            continue

        chunk_id = str(raw_chunk_id)

        page = chunk.get("page")

        invalid_page = (
            page is not None
            and type(page) not in (int, str)
        )

        invalid_metadata = any(
            chunk.get(field) is not None
            and not isinstance(chunk.get(field), str)
            for field in ("section", "article", "brand")
        )

        if invalid_page or invalid_metadata:
            _register_excluded_chunk(
                report,
                chunk_id=chunk_id,
                reason_code="INVALID_METADATA",
                reason="Некорректные метаданные",
                llm_checked=False,
                llm_failed=False,
            )
            continue

        text = chunk["text"]

        regex_verdict = detect_injection_regex(text)

        masked_text, entities = mask_pii(text)
        report.masked_pii += len(entities)

        safe_chunk = {**chunk, "text": masked_text}

        suspicious = regex_verdict.suspicious
        llm_parts = [masked_text]
        regex_parts = [text]

        for field_name in ("page", "section", "article", "brand"):
            value = chunk.get(field_name)

            if isinstance(value, str) and value:
                metadata_verdict = detect_injection_regex(value)

                if metadata_verdict.suspicious:
                    suspicious = True

                regex_parts.append(value)

                masked_value, metadata_entities = mask_pii(value)
                safe_chunk[field_name] = masked_value
                report.masked_pii += len(metadata_entities)

                llm_parts.append(f"{field_name}: {masked_value}")

        if not suspicious and len(regex_parts) > 1:
            combined_verdict = detect_injection_regex(
                " ".join(regex_parts)
            )
            suspicious = combined_verdict.suspicious

        if suspicious:
            report.llm_checks += 1
            try:
                verdict = await detect_injection_llm(
                    "\n".join(llm_parts)
                )
            except Exception:  # noqa: BLE001
                _register_excluded_chunk(
                    report,
                    chunk_id=chunk_id,
                    reason_code="LLM_CHECK_FAILED",
                    reason="Ошибка проверки LLM",
                    llm_checked=True,
                    llm_failed=True,
                )
                continue

            if (
                not isinstance(verdict, InjectionVerdict)
                or type(verdict.suspicious) is not bool
                or type(verdict.llm_failed) is not bool
                or not isinstance(verdict.reason, str)
            ):
                _register_excluded_chunk(
                    report,
                    chunk_id=chunk_id,
                    reason_code="INVALID_LLM_VERDICT",
                    reason="Некорректный вердикт LLM",
                    llm_checked=True,
                    llm_failed=True,
                )
                continue

            if verdict.llm_failed:
                _register_excluded_chunk(
                    report,
                    chunk_id=chunk_id,
                    reason_code="LLM_CHECK_FAILED",
                    reason="Ошибка проверки LLM",
                    llm_checked=True,
                    llm_failed=True,
                )
                continue

            if verdict.suspicious:
                _register_excluded_chunk(
                    report,
                    chunk_id=chunk_id,
                    reason_code="PROMPT_INJECTION",
                    reason="Подтверждена prompt injection",
                    llm_checked=True,
                    llm_failed=False,
                )
                continue

        safe_chunks.append(safe_chunk)

    report.accepted_chunks = len(safe_chunks)

    return safe_chunks, report


_SUSPICIOUS_PRICE_PATTERN = re.compile(
    r"(?<![\d.,])1(?:[.,]0{1,2})?\s*"
    r"(?:руб(?:ль|ля|лей|\.)?|BYN\b|RUB\b|₽)",
    re.IGNORECASE,
)


def guard_output(card_json: str) -> tuple[str, list[str]]:
    """Проверить выходной JSON на PII и следы инъекций."""

    warnings: list[str] = []

    def clean_text(text: str) -> str:
        verdict = detect_injection_regex(text)

        if verdict.suspicious:
            warnings.append(
                f"Prompt injection: {verdict.reason}"
            )

        if _SUSPICIOUS_PRICE_PATTERN.search(text):
            warnings.append(
                "Подозрительная цена: 1 рубль"
            )

        masked_text, entities = mask_pii(text)

        for entity in entities:
            warnings.append(
                f"PII masked: {entity.kind}"
            )

        return masked_text

    def clean_value(value):
        if isinstance(value, str):
            return clean_text(value)

        if isinstance(value, list):
            return [
                clean_value(item) for item in value
            ]

        if isinstance(value, dict):
            result = {}

            for key, item in value.items():
                safe_key = clean_text(key)

                if safe_key in result:
                    raise ValueError(
                        "Конфликт ключей после маскирования"
                    )

                result[safe_key] = clean_value(item)

            return result

        return value

    try:
        data = json.loads(card_json)
    except json.JSONDecodeError:
        raise ValueError(
            "Некорректный JSON карточки товара"
        ) from None

    if not isinstance(data, dict):
        raise TypeError(
            "Карточка товара должна быть JSON-объектом"
        )

    cleaned_data = clean_value(data)

    return (
        json.dumps(cleaned_data, ensure_ascii=False),
        warnings,
    )
