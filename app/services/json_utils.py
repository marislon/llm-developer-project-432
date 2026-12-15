"""Извлечение JSON-объектов из ответов LLM."""

import json


class LLMJsonError(ValueError):
    """Ответ LLM не содержит корректного JSON-объекта."""


def parse_llm_json(text) -> dict:
    """Извлечь JSON из чистого или оформленного ответа LLM."""

    if isinstance(text, dict):
        return text

    source = str(text).strip()
    start = source.find("{")

    if start == -1:
        raise LLMJsonError(
            "В ответе LLM не найден JSON-объект"
        )

    try:
        result, _end = json.JSONDecoder().raw_decode(
            source[start:]
        )
    except json.JSONDecodeError as exc:
        raise LLMJsonError(
            f"Некорректный JSON: {exc}"
        ) from exc

    if not isinstance(result, dict):
        raise LLMJsonError(
            "Ожидался JSON-объект"
        )

    return result


def ensure_json(text) -> str:
    """Вернуть извлечённый JSON в строковом формате."""

    return json.dumps(
        parse_llm_json(text),
        ensure_ascii=False,
    )
