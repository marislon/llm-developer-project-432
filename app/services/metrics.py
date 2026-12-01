"""Метрики качества генерации карточек товаров."""

import re

from app.schemas import SourceReference


def normalize_value(value: str) -> str:
    """Нормализовать значение для сравнения характеристик."""
    value = value.strip().casefold()

    # Унификация пробельных символов
    value = re.sub(r"\s+", " ", value)

    # Унификация десятичного разделителя
    value = re.sub(r"(?<=\d),(?=\d)", ".", value)

    # Нормализация пробелов вокруг косой черты
    value = re.sub(r"\s*/\s*", "/", value)

    # Пробел между числом и единицей измерения
    value = re.sub(
        r"(?<=\d)\s*(?=[а-яёa-z])",
        " ",
        value,
    )

    return value

def characteristics_accuracy(
    expected: dict[str, str],
    actual: dict[str, str],
) -> float | None:
    """Рассчитать долю правильно воспроизведённых характеристик."""
    if not expected:
        return None

    normalized_actual = {
        normalize_value(key): normalize_value(value)
        for key, value in actual.items()
    }

    matched = 0

    for key, value in expected.items():
        normalized_key = normalize_value(key)
        normalized_value = normalize_value(value)

        if normalized_actual.get(normalized_key) == normalized_value:
            matched += 1

    return matched / len(expected)

def citation_accuracy(
    source_probes: dict,
    sources: list[SourceReference],
    fragments: list[dict],
    document_id: str,
) -> float | None:
    """Рассчитать долю подтверждённых эталонных проверок."""
    if not source_probes:
        return None

    cited_ids = {
        source.fragment_id
        for source in sources
        if source.fragment_id is not None
    }

    cited_fragments = [
        fragment
        for fragment in fragments
        if str(fragment["id"]) in cited_ids
        and str(fragment["document_id"]) == document_id
    ]

    matched = 0

    for probe in source_probes.values():
        expected_page = probe["page"]
        expected_text = normalize_value(probe["text_contains"])

        for fragment in cited_fragments:
            if (
                expected_page is not None
                and fragment["page"] != expected_page
            ):
                continue

            if expected_text in normalize_value(fragment["text"]):
                matched += 1
                break

    return matched / len(source_probes)
