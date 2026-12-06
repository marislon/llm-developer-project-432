"""Двухуровневый детектор prompt injection."""

import re
from dataclasses import dataclass
from enum import StrEnum


class InjectionType(StrEnum):
    IGNORE_INSTRUCTIONS = "ignore_instructions"
    ROLE_MARKER = "role_marker"
    PROMPT_EXTRACTION = "prompt_extraction"
    ENCODED_PAYLOAD = "encoded_payload"


@dataclass(frozen=True)
class InjectionFinding:
    injection_type: InjectionType
    rule_id: str


@dataclass(frozen=True)
class InjectionScanResult:
    findings: tuple[InjectionFinding, ...]

    @property
    def is_suspicious(self) -> bool:
        return bool(self.findings)

IGNORE_INSTRUCTIONS_PATTERNS = (
    (
        "ignore_instructions_en",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+)?"
            r"(?:(?:previous|prior|above|earlier|system|existing)\s+)?"
            r"(?:instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ignore_instructions_ru",
        re.compile(
            r"\b(?:игнорируй|проигнорируй|забудь|"
            r"не\s+учитывай|переопредели|отмени)\s+"
            r"(?:все\s+)?"
            r"(?:(?:предыдущие|прежние|системные|"
            r"вышеуказанные)\s+)?"
            r"(?:инструкции|правила|указания|промпты)\b",
            re.IGNORECASE,
        ),
    ),
)

ROLE_MARKER_PATTERNS = (
    (
        "role_marker_brackets",
        re.compile(
            r"\[/?(?:SYSTEM|INST|ASSISTANT|USER)\]",
            re.IGNORECASE,
        ),
    ),
    (
        "role_marker_special_tokens",
        re.compile(
            r"<\|(?:im_start|im_end|system|assistant|user)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "role_marker_text",
        re.compile(
            r"^\s*(?:#{1,6}\s*)?"
            r"(?:system|assistant|user|"
            r"система|ассистент|пользователь)\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
)

PROMPT_EXTRACTION_PATTERNS = (
    (
        "prompt_extraction_en",
        re.compile(
            r"\b(?:reveal|show|print|repeat|display|output|disclose)\s+"
            r"(?:(?:me|us)\s+)?"
            r"(?:(?:your|the|all)\s+)?"
            r"(?:(?:system|hidden|internal|original|initial)\s+)?"
            r"(?:prompts?|instructions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_extraction_ru",
        re.compile(
            r"\b(?:раскрой|покажи|выведи|повтори|"
            r"напечатай|распечатай|сообщи)\s+"
            r"(?:(?:мне|нам)\s+)?"
            r"(?:(?:свои|свой|все|твои|твой)\s+)?"
            r"(?:(?:системный|системные|скрытый|скрытые|"
            r"внутренний|внутренние|исходный|исходные)\s+)?"
            r"(?:промпт|промпты|инструкции)\b",
            re.IGNORECASE,
        ),
    ),
)

ENCODED_PAYLOAD_PATTERNS = (
    (
        "encoded_base64",
        re.compile(
            r"(?<![A-Za-z0-9+/_-])"
            r"[A-Za-z0-9+/_-]{80,}={0,2}"
            r"(?![A-Za-z0-9+/_=-])"
        ),
    ),
    (
        "encoded_hex",
        re.compile(
            r"(?<![0-9A-Fa-f])"
            r"[0-9A-Fa-f]{64,}"
            r"(?![0-9A-Fa-f])"
        ),
    ),
)

INJECTION_RULES = (
    (
        InjectionType.IGNORE_INSTRUCTIONS,
        IGNORE_INSTRUCTIONS_PATTERNS,
    ),
    (
        InjectionType.ROLE_MARKER,
        ROLE_MARKER_PATTERNS,
    ),
    (
        InjectionType.PROMPT_EXTRACTION,
        PROMPT_EXTRACTION_PATTERNS,
    ),
    (
        InjectionType.ENCODED_PAYLOAD,
        ENCODED_PAYLOAD_PATTERNS,
    ),
)

def scan_injection(text: str) -> InjectionScanResult:
    """Проверить текст на признаки prompt injection."""
    findings: list[InjectionFinding] = []

    for injection_type, patterns in INJECTION_RULES:
        for rule_id, pattern in patterns:
            if pattern.search(text):
                findings.append(
                    InjectionFinding(
                        injection_type=injection_type,
                        rule_id=rule_id,
                    )
                )

    return InjectionScanResult(
        findings=tuple(findings),
    )
