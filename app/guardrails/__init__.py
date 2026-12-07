
"""Публичный интерфейс механизмов защиты LLM-сервиса."""
import json
import re
from dataclasses import dataclass, field

from app.core.config import settings
from app.guardrails.injection import (
    InjectionVerdict,
    detect_injection_llm,
    detect_injection_regex,
)
from app.guardrails.pii import mask_pii


@dataclass
class GuardReport:
    """Отчёт о результатах проверки безопасности контекста."""

    masked_pii: int = 0
    suspicious_chunks: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        """Определить необходимость ручной проверки."""
        return (
            len(self.suspicious_chunks)
            > settings.suspicious_chunk_limit
        )


async def guard_context(
    chunks: list[dict],
) -> tuple[list[dict], GuardReport]:
    """Проверить и очистить фрагменты контекста."""

    safe_chunks: list[dict] = []
    report = GuardReport()

    for chunk in chunks:
        chunk_id = str(chunk["id"])
        text = chunk["text"]

        regex_verdict = detect_injection_regex(text)

        masked_text, entities = mask_pii(text)
        report.masked_pii += len(entities)

        safe_chunk = {**chunk, "text": masked_text}

        if regex_verdict.suspicious:
            try:
                verdict = await detect_injection_llm(masked_text)

                if not isinstance(verdict, InjectionVerdict):
                    raise TypeError("Некорректный вердикт LLM")

            except Exception:  # noqa: BLE001
                report.suspicious_chunks.append(chunk_id)
                continue

            if verdict.suspicious:
                report.suspicious_chunks.append(chunk_id)
                continue

        safe_chunks.append(safe_chunk)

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
