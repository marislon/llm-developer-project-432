
"""Публичный интерфейс обнаружения и маскирования PII."""

from dataclasses import dataclass

from app.security.pii import mask_pii as _mask_pii


@dataclass(frozen=True)
class MaskedEntity:
    """Сведения о замаскированной персональной сущности."""

    kind: str
    placeholder: str


def mask_pii(text: str) -> tuple[str, list[MaskedEntity]]:
    """Замаскировать PII и вернуть список найденных сущностей."""
    result = _mask_pii(text)

    entities = [
        MaskedEntity(
            kind=finding.pii_type.value,
            placeholder=finding.placeholder,
        )
        for finding in result.findings
    ]

    return result.masked_text, entities


def contains_pii(text: str) -> bool:
    """Проверить наличие персональных данных в тексте."""
    return bool(_mask_pii(text).findings)
