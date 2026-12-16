import re
from dataclasses import dataclass
from enum import StrEnum

import phonenumbers


class PIIType(StrEnum):
    PHONE = "phone"
    EMAIL = "email"
    INN = "inn"
    CARD = "card"


@dataclass(frozen=True)
class PIIFinding:
    pii_type: PIIType
    placeholder: str


@dataclass(frozen=True)
class PIIMaskingResult:
    masked_text: str
    findings: tuple[PIIFinding, ...]


@dataclass(frozen=True)
class _PIIMatch:
    pii_type: PIIType
    start: int
    end: int


EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])"
    r"[a-zA-Z0-9._%+-]+"
    r"@"
    r"[a-zA-Z0-9-]+"
    r"(?:\.[a-zA-Z0-9-]+)*"
    r"\.[a-zA-Z]{2,}"
    r"(?![\w-])"
)

PHONE_PATTERN = re.compile(
    r"(?<![\w+])"
    r"(?:"
    r"(?:\+7|8)[ \t-]?(?:\([0-9]{3}\)|[0-9]{3})"
    r"|"
    r"\+375[ \t-]?(?:\([0-9]{2}\)|[0-9]{2})"
    r")"
    r"[ \t-]?[0-9]{3}"
    r"[ \t-]?[0-9]{2}"
    r"[ \t-]?[0-9]{2}"
    r"(?!\w)"
)

INN_PATTERN = re.compile(r"(?<!\w)(?:[0-9]{12}|[0-9]{10})(?!\w)")

LABELED_INN_PATTERN = re.compile(
    r"\bИНН(?:[ \t]+компании)?[ \t]*:?[ \t]*"
    r"([0-9]{12}|[0-9]{10})(?!\w)",
    re.IGNORECASE,
)

CARD_PATTERN = re.compile(
    r"(?<!\w)"
    r"(?:[0-9][ \t-]?){12,18}[0-9]"
    r"(?!\w)"
)

GROUPED_CARD_PATTERN = re.compile(
    r"(?<!\w)"
    r"[0-9]{4}(?:[ \t-][0-9]{4}){3}"
    r"(?!\w)"
)


def is_valid_inn(value: str) -> bool:
    if not value.isascii() or not value.isdigit():
        return False

    digits = [int(char) for char in value]

    if len(digits) == 10:
        weights = (2, 4, 10, 3, 5, 9, 4, 6, 8)
        checksum = (
            sum(
                digit * weight
                for digit, weight in zip(digits[:9], weights, strict=True)
            )
            % 11
            % 10
        )

        return checksum == digits[9]

    if len(digits) == 12:
        weights_11 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
        weights_12 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)

        checksum_11 = (
            sum(
                digit * weight
                for digit, weight in zip(digits[:10], weights_11, strict=True)
            )
            % 11
            % 10
        )

        checksum_12 = (
            sum(
                digit * weight
                for digit, weight in zip(digits[:11], weights_12, strict=True)
            )
            % 11
            % 10
        )

        return checksum_11 == digits[10] and checksum_12 == digits[11]

    return False


def is_valid_card(value: str) -> bool:
    normalized = re.sub(r"[ \t-]", "", value)

    if not normalized.isascii() or not normalized.isdigit():
        return False

    if not 13 <= len(normalized) <= 19:
        return False

    if len(set(normalized)) == 1:
        return False

    total = 0

    for index, char in enumerate(reversed(normalized)):
        digit = int(char)

        if index % 2 == 1:
            digit *= 2

            if digit > 9:
                digit -= 9

        total += digit

    return total % 10 == 0

def _collect_phone_matches(text: str) -> list[_PIIMatch]:
    matches: list[_PIIMatch] = []

    for region in (None, "BY", "RU"):
        for match in phonenumbers.PhoneNumberMatcher(text, region):
            candidate = _PIIMatch(
                pii_type=PIIType.PHONE,
                start=match.start,
                end=match.end,
            )

            if candidate not in matches:
                matches.append(candidate)

    for match in PHONE_PATTERN.finditer(text):
        candidate = _PIIMatch(
            pii_type=PIIType.PHONE,
            start=match.start(),
            end=match.end(),
        )

        if candidate not in matches:
            matches.append(candidate)

    return matches

def _collect_card_matches(text: str) -> list[_PIIMatch]:
    matches: list[_PIIMatch] = []

    for match in GROUPED_CARD_PATTERN.finditer(text):
        if is_valid_card(match.group()):
            matches.append(
                _PIIMatch(
                    pii_type=PIIType.CARD,
                    start=match.start(),
                    end=match.end(),
                )
            )

    for match in CARD_PATTERN.finditer(text):
        if any(
            match.start() < existing.end and match.end() > existing.start
            for existing in matches
        ):
            continue

        if is_valid_card(match.group()):
            matches.append(
                _PIIMatch(
                    pii_type=PIIType.CARD,
                    start=match.start(),
                    end=match.end(),
                )
            )

    return matches


def _collect_matches(text: str) -> list[_PIIMatch]:
    matches: list[_PIIMatch] = []

    for match in EMAIL_PATTERN.finditer(text):
        matches.append(
            _PIIMatch(
                pii_type=PIIType.EMAIL,
                start=match.start(),
                end=match.end(),
            )
        )

    for match in INN_PATTERN.finditer(text):
        if is_valid_inn(match.group()):
            matches.append(
                _PIIMatch(
                    pii_type=PIIType.INN,
                    start=match.start(),
                    end=match.end(),
                )
            )

    labeled_inn_spans = [
        match.span(1)
        for match in LABELED_INN_PATTERN.finditer(text)
    ]

    matches.extend(
        match
        for match in _collect_phone_matches(text)
        if not any(
            match.start >= start and match.end <= end
            for start, end in labeled_inn_spans
        )
    )

    matches.extend(_collect_card_matches(text))

    return matches


def _resolve_overlaps(
    matches: list[_PIIMatch],
) -> list[_PIIMatch]:
    ordered = sorted(
        matches,
        key=lambda match: (match.start, -match.end),
    )

    resolved: list[_PIIMatch] = []

    for match in ordered:
        if not resolved or match.start >= resolved[-1].end:
            resolved.append(match)
            continue

        previous = resolved[-1]

        resolved[-1] = _PIIMatch(
            pii_type=previous.pii_type,
            start=previous.start,
            end=max(previous.end, match.end),
        )

    return resolved


def mask_pii(text: str) -> PIIMaskingResult:
    matches = _resolve_overlaps(_collect_matches(text))

    counters: dict[PIIType, int] = {}
    findings: list[PIIFinding] = []
    parts: list[str] = []

    cursor = 0

    for match in matches:
        counters[match.pii_type] = counters.get(match.pii_type, 0) + 1

        placeholder = f"[{match.pii_type.value.upper()}_{counters[match.pii_type]}]"

        parts.append(text[cursor : match.start])
        parts.append(placeholder)

        findings.append(
            PIIFinding(
                pii_type=match.pii_type,
                placeholder=placeholder,
            )
        )

        cursor = match.end

    parts.append(text[cursor:])

    return PIIMaskingResult(
        masked_text="".join(parts),
        findings=tuple(findings),
    )
