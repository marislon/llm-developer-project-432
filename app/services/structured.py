"""Валидация и исправление структурированных ответов LLM."""

from pydantic import ValidationError

from app.agents.prompts import (
    field_repair_prompt,
    generator_agent,
    healing_prompt,
)
from app.core.config import settings
from app.core.logging import get_logger
from app.llm.client import run_agent
from app.schemas.cards import CardDraft
from app.services.json_utils import parse_llm_json
from app.services.validation import (
    get_invalid_fields,
    preserve_valid_fields,
)

log = get_logger(__name__)


class CardValidationError(ValueError):
    """Не удалось получить корректную карточку товара."""


async def generate_with_healing(
    agent,
    original_prompt: str,
    *,
    runner=None,
) -> CardDraft:
    """Генерация с двумя дополнительными попытками исправления."""

    if runner is None:
        runner = run_agent

    response = await runner(agent, original_prompt)

    max_healing_attempts = 2
    original_data = None
    invalid_fields = set()
    field_repair_attempted = False
    field_repair_pending = False

    for attempt in range(max_healing_attempts + 1):
        try:
            if isinstance(response, CardDraft):
                current_data = response.model_dump()
            else:
                current_data = parse_llm_json(response)

            if field_repair_pending:
                field_name = next(iter(invalid_fields))

                if set(current_data) != {field_name}:
                    raise ValueError(
                        f"Ожидался JSON только с полем {field_name}"
                    )

                current_data = {
                    **original_data,
                    field_name: current_data[field_name],
                }
                field_repair_pending = False

            if original_data is not None:
                current_data = preserve_valid_fields(
                    original=original_data,
                    corrected=current_data,
                    invalid_fields=invalid_fields,
                )

            return CardDraft.model_validate(current_data)

        except (ValidationError, ValueError) as exc:
            log.warning(
                "card_validation_failed",
                attempt=attempt + 1,
                error_type=type(exc).__name__,
            )

            if (
                isinstance(exc, ValidationError)
                and original_data is None
            ):
                original_data = current_data
                invalid_fields = get_invalid_fields(exc)

            if attempt == max_healing_attempts:
                raise CardValidationError(
                    str(exc)
                ) from exc

            if (
                original_data is not None
                and len(invalid_fields) == 1
                and not field_repair_attempted
            ):
                field_name = next(iter(invalid_fields))

                repair_request = field_repair_prompt(
                    draft=original_data,
                    field_name=field_name,
                    validation_error=str(exc),
                    original_prompt=original_prompt,
                )

                field_repair_attempted = True
                field_repair_pending = True

            else:
                field_repair_pending = False

                repair_request = healing_prompt(
                    original_prompt=original_prompt,
                    invalid_response=str(response),
                    validation_error=str(exc),
                )

            repair_agent = agent.clone(
                model=settings.llm_cheap_model,
            )

            response = await runner(
                repair_agent,
                repair_request,
            )

    raise CardValidationError(
        "Исчерпаны попытки исправления карточки"
    )


async def validate_or_retry(prompt: str) -> CardDraft:
    """Получить валидную карточку не более чем за три попытки."""

    return await generate_with_healing(
        generator_agent,
        prompt,
    )


async def regenerate_field(
    draft: CardDraft,
    field: str,
    error: str,
) -> CardDraft:
    """Исправить указанное поле, сохранив остальные данные."""

    if field not in CardDraft.model_fields:
        raise CardValidationError(
            f"Неизвестное поле карточки: {field}"
        )

    original_data = draft.model_dump(mode="json")

    prompt = field_repair_prompt(
        draft=original_data,
        field_name=field,
        validation_error=error,
    )

    repair_agent = generator_agent.clone(
        model=settings.llm_cheap_model,
    )

    response = await run_agent(repair_agent, prompt)

    try:
        corrected = parse_llm_json(response)

        if field not in corrected:
            raise CardValidationError(
                f"В ответе отсутствует поле {field}"
            )

        updated = {
            **original_data,
            field: corrected[field],
        }

        return CardDraft.model_validate(updated)

    except (ValidationError, ValueError) as exc:
        raise CardValidationError(str(exc)) from exc


def confidence_gate(draft: CardDraft) -> str:
    """Определить необходимость проверки человеком."""

    if draft.confidence < settings.confidence_threshold:
        return "needs_review"

    return "done"
