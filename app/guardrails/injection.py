
"""Публичный интерфейс обнаружения prompt injection."""

from dataclasses import dataclass

from app.security.injection import scan_injection
from app.security.injection_detector import check_injection_with_llm


@dataclass
class InjectionVerdict:
    """Вердикт проверки на prompt injection."""

    suspicious: bool
    reason: str = ""
    llm_failed: bool = False


def detect_injection_regex(text: str) -> InjectionVerdict:
    """Проверить текст правилами обнаружения инъекций."""
    result = scan_injection(text)

    if not result.is_suspicious:
        return InjectionVerdict(suspicious=False)

    reason = "; ".join(
        finding.rule_id for finding in result.findings
    )

    return InjectionVerdict(
        suspicious=True,
        reason=reason,
    )


async def detect_injection_llm(text: str) -> InjectionVerdict:
    """Проверить текст дешёвой моделью."""
    result = await check_injection_with_llm(text)

    return InjectionVerdict(
        suspicious=result.is_suspicious,
        reason=result.reason,
        llm_failed=result.llm_failed,
    )
