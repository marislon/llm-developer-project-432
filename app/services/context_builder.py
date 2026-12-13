import dataclasses
from dataclasses import dataclass

from app.security.pii import PIIFinding, mask_pii


@dataclass
class ContextResult:
    text: str
    fragment_ids: list[str]
    size: int
    pii_findings: list[PIIFinding] = dataclasses.field(default_factory=list)
    guard_report: dict | None = None

def format_fragment(fragment: dict) -> str:
    lines = [
        f"[fragment_id: {fragment['id']}]",
        f"document_id: {fragment['document_id']}",
        f"ord: {fragment['ord']}",
    ]

    for field in ("page", "section", "article", "brand"):
        value = fragment.get(field)
        if value is not None and value != "":
            lines.append(f"{field}: {value}")

    lines.append("")
    lines.append(fragment["text"].strip())

    return "\n".join(lines)

def build_context(
    fragments: list[dict],
    max_chars: int = 6000,
) -> ContextResult:
    blocks: list[str] = []
    fragment_ids: list[str] = []

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()

    current_size = 0
    pii_findings: list[PIIFinding] = []
    separator = "\n\n"

    for fragment in fragments:
        fragment_id = fragment["id"]
        masking = mask_pii(fragment["text"])
        fragment = {**fragment, "text": masking.masked_text}
        fragment_pii_findings = list(masking.findings)

        for field in ("page", "section", "article", "brand"):
            value = fragment.get(field)

            if isinstance(value, str) and value:
                metadata_masking = mask_pii(value)
                fragment[field] = metadata_masking.masked_text
                fragment_pii_findings.extend(metadata_masking.findings)
        normalized_text = " ".join(fragment["text"].split())

        if not normalized_text:
            continue

        if fragment_id in seen_ids:
            continue

        if normalized_text in seen_texts:
            continue

        block = format_fragment(fragment)

        additional_size = len(block)
        if blocks:
            additional_size += len(separator)

        if current_size + additional_size > max_chars:
            continue

        blocks.append(block)
        fragment_ids.append(fragment_id)
        pii_findings.extend(fragment_pii_findings)

        seen_ids.add(fragment_id)
        seen_texts.add(normalized_text)

        current_size += additional_size

    return ContextResult(
        text=separator.join(blocks),
        fragment_ids=fragment_ids,
        size=current_size,
        pii_findings=pii_findings,
    )
