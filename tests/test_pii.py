import pytest

from app.security.pii import PIIType, mask_pii


@pytest.mark.parametrize(
    ("value", "pii_type", "placeholder"),
    [
        ("manager@example.com", PIIType.EMAIL, "[EMAIL_1]"),
        ("+7 (000) 000-00-00", PIIType.PHONE, "[PHONE_1]"),
        ("+375 (00) 000-00-00", PIIType.PHONE, "[PHONE_1]"),
        ("+44 20 7946 0958", PIIType.PHONE, "[PHONE_1]"),
        ("+1 202 555 0123", PIIType.PHONE, "[PHONE_1]"),
        ("+49 30 123456", PIIType.PHONE, "[PHONE_1]"),
        ("+48 512 345 678", PIIType.PHONE, "[PHONE_1]"),
        ("029 123 45 67", PIIType.PHONE, "[PHONE_1]"),
        ("80 29 123 45 67", PIIType.PHONE, "[PHONE_1]"),
        ("8 (912) 345-67-89", PIIType.PHONE, "[PHONE_1]"),
        ("1234567894", PIIType.INN, "[INN_1]"),
        ("123456789047", PIIType.INN, "[INN_1]"),
        ("4111 1111 1111 1111", PIIType.CARD, "[CARD_1]"),
    ],
)
def test_mask_pii(value, pii_type, placeholder):
    result = mask_pii(value)

    assert result.masked_text == placeholder
    assert len(result.findings) == 1
    assert result.findings[0].pii_type == pii_type
    assert result.findings[0].placeholder == placeholder
    assert value not in repr(result)


@pytest.mark.parametrize(
    "text",
    [
        "Артикул: 1234567895",
        "Артикул: 123456789048",
        "4111111111111112",
        "Мощность: 1500 Вт",
        "Цена: 2500 рублей",
        "Дата: 05.12.2026",
        "",
    ],
)
def test_mask_pii_preserves_clean_text(text):
    result = mask_pii(text)

    assert result.masked_text == text
    assert result.findings == ()


def test_mask_pii_multiple_phones():
    text = "Телефоны: +7 (000) 000-00-00, +375 (00) 000-00-00"

    result = mask_pii(text)

    assert result.masked_text == "Телефоны: [PHONE_1], [PHONE_2]"
    assert len(result.findings) == 2


def test_mask_pii_repeated_email():
    text = "manager@example.com; manager@example.com"

    result = mask_pii(text)

    assert result.masked_text == "[EMAIL_1]; [EMAIL_2]"
    assert len(result.findings) == 2


def test_mask_pii_overlapping_matches():
    text = "1234567894@example.com"

    result = mask_pii(text)

    assert result.masked_text == "[EMAIL_1]"
    assert len(result.findings) == 1
    assert result.findings[0].pii_type == PIIType.EMAIL


def test_mask_pii_mixed_text():
    text = (
        "Мощность: 1500 Вт; "
        "Телефон: +7 (000) 000-00-00; "
        "ИНН: 1234567894; "
        "Артикул: 1234567895; "
        "Карта: 4111 1111 1111 1111; "
        "Email: manager@example.com"
    )

    result = mask_pii(text)

    assert result.masked_text == (
        "Мощность: 1500 Вт; "
        "Телефон: [PHONE_1]; "
        "ИНН: [INN_1]; "
        "Артикул: 1234567895; "
        "Карта: [CARD_1]; "
        "Email: [EMAIL_1]"
    )
    assert len(result.findings) == 4


def test_mask_pii_idempotency():
    first = mask_pii("Телефон: +7 (000) 000-00-00")
    second = mask_pii(first.masked_text)

    assert second.masked_text == first.masked_text
    assert second.findings == ()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Карта: 4111 1111 1111 1111 2026",
            "Карта: [CARD_1] 2026",
        ),
        (
            "Код: 123 4111 1111 1111 1111",
            "Код: 123 [CARD_1]",
        ),
    ],
)
def test_mask_pii_card_with_adjacent_numbers(text, expected):
    result = mask_pii(text)

    assert result.masked_text == expected
    assert len(result.findings) == 1
    assert result.findings[0].pii_type == PIIType.CARD

def test_mask_pii_multiple_international_phones():
    text = (
        "UK: +44 20 7946 0958; "
        "USA: +1 202 555 0123; "
        "BY: 029 123 45 67"
    )

    result = mask_pii(text)

    assert result.masked_text == (
        "UK: [PHONE_1]; "
        "USA: [PHONE_2]; "
        "BY: [PHONE_3]"
    )
    assert len(result.findings) == 3
    assert all(
        finding.pii_type == PIIType.PHONE
        for finding in result.findings
    )


def test_mask_pii_phone_detected_by_multiple_methods():
    text = "Телефон: +7 (912) 345-67-89"

    result = mask_pii(text)

    assert result.masked_text == "Телефон: [PHONE_1]"
    assert len(result.findings) == 1
    assert result.findings[0].pii_type == PIIType.PHONE


def test_mask_pii_preserves_product_specifications():
    text = (
        "Мощность: 1500 Вт; "
        "Напряжение: 220-240 В; "
        "Частота: 50-60 Гц; "
        "Размеры: 250 x 180 x 320 мм; "
        "Артикул: 1234567895; "
        "Серийный номер: SN1234567890"
    )

    result = mask_pii(text)

    assert result.masked_text == text
    assert result.findings == ()
