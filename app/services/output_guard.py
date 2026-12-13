"""Выходной контроль карточки до передачи критику."""
from app.guardrails import guard_output
from app.schemas import CardDraft


def check_card(draft: CardDraft, attempt: int, report: dict) -> CardDraft | None:
    try:
        cleaned, warnings = guard_output(draft.model_dump_json())
        safe = CardDraft.model_validate_json(cleaned)
    except (ValueError, TypeError):
        safe = None
        warnings = ["Некорректный результат выходного контроля"]
    for warning in warnings:
        pii = warning.startswith("PII masked:")
        report["output_masked_pii"] = report.get("output_masked_pii", 0) + int(pii)
        report.setdefault("output_events", []).append({
            "attempt": attempt, "stage": "output", "code": "PII_MASKED" if pii else "UNSAFE_OUTPUT",
            "severity": "warning" if pii else "error",
            "message": "Персональные данные замаскированы" if pii else "Небезопасный результат генерации",
        })
        if not pii:
            safe = None
    if safe is None:
        report["blocked"] = True
        report["block_reason"] = "Небезопасный результат генерации"
    return safe
