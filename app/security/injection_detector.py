
"""Координация двухуровневой проверки на prompt injection."""

from dataclasses import dataclass

from app.agents.prompts import (
    injection_detector_agent,
    injection_detector_prompt,
)
from app.llm.client import run_agent
from app.schemas import InjectionReport
from app.security.injection import InjectionFinding, scan_injection
from app.security.pii import PIIFinding, mask_pii


@dataclass(frozen=True)
class InjectionDetectionResult:
    """Результат комплексной проверки фрагмента."""

    is_suspicious: bool
    rule_findings: tuple[InjectionFinding, ...]
    llm_checked: bool
    llm_failed: bool
    reason: str
    masked_text: str
    pii_findings: tuple[PIIFinding, ...]


@dataclass(frozen=True)
class LLMInjectionResult:
    """Результат проверки фрагмента дешёвой моделью."""

    is_suspicious: bool
    reason: str
    llm_failed: bool = False


async def check_injection_with_llm(
    text: str,
) -> LLMInjectionResult:
    """Проверить фрагмент дешёвой LLM с политикой fail-closed."""

    try:
        masked_text = mask_pii(text).masked_text

        report = await run_agent(
            injection_detector_agent,
            injection_detector_prompt(masked_text),
        )

        if not isinstance(report, InjectionReport):
            raise TypeError("Некорректный тип ответа детектора")

        safe_reason = mask_pii(report.reason).masked_text

        return LLMInjectionResult(
            is_suspicious=report.is_injection,
            reason=safe_reason,
        )

    except Exception:  # noqa: BLE001
        return LLMInjectionResult(
            is_suspicious=True,
            reason="Ошибка LLM-проверки: фрагмент заблокирован",
            llm_failed=True,
        )


async def detect_injection(
    fragment_text: str,
) -> InjectionDetectionResult:
    """Проверить фрагмент правилами и при необходимости дешёвой LLM."""

    scan_result = scan_injection(fragment_text)
    masking_result = mask_pii(fragment_text)

    if not scan_result.is_suspicious:
        return InjectionDetectionResult(
            is_suspicious=False,
            rule_findings=scan_result.findings,
            llm_checked=False,
            llm_failed=False,
            reason="Правила не обнаружили признаков инъекции",
            masked_text=masking_result.masked_text,
            pii_findings=masking_result.findings,
        )

    llm_result = await check_injection_with_llm(
        masking_result.masked_text,
    )

    return InjectionDetectionResult(
        is_suspicious=llm_result.is_suspicious,
        rule_findings=scan_result.findings,
        llm_checked=True,
        llm_failed=llm_result.llm_failed,
        reason=llm_result.reason,
        masked_text=masking_result.masked_text,
        pii_findings=masking_result.findings,
    )
