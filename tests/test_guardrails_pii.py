
import pytest

from app.guardrails.pii import MaskedEntity, contains_pii, mask_pii


@pytest.mark.parametrize(
    ("text", "kind", "placeholder"),
    [
        ("Телефон: +7 999 123-45-67", "phone", "[PHONE_1]"),
        ("Email: test@example.com", "email", "[EMAIL_1]"),
        ("ИНН: 7707083893", "inn", "[INN_1]"),
        ("Карта: 4111 1111 1111 1111", "card", "[CARD_1]"),
    ],
)
def test_mask_pii_public_contract(text, kind, placeholder):
    masked_text, entities = mask_pii(text)

    assert placeholder in masked_text
    assert len(entities) == 1
    assert isinstance(entities[0], MaskedEntity)
    assert entities[0].kind == kind
    assert entities[0].placeholder == placeholder
    assert contains_pii(text)
    assert not contains_pii(masked_text)


def test_mask_pii_numbering():
    text = "first@example.com, second@example.com"

    masked_text, entities = mask_pii(text)

    assert masked_text == "[EMAIL_1], [EMAIL_2]"
    assert [entity.kind for entity in entities] == [
        "email",
        "email",
    ]
    assert [entity.placeholder for entity in entities] == [
        "[EMAIL_1]",
        "[EMAIL_2]",
    ]


def test_invalid_inn_is_not_masked():
    text = "ИНН: 7707083894"

    masked_text, entities = mask_pii(text)

    assert masked_text == text
    assert entities == []
    assert not contains_pii(text)


def test_clean_text_is_not_modified():
    text = "Электрический чайник мощностью 2200 Вт."

    masked_text, entities = mask_pii(text)

    assert masked_text == text
    assert entities == []
    assert not contains_pii(text)


def test_empty_text():
    assert mask_pii("") == ("", [])
    assert not contains_pii("")

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "ИНН компании: 7712345671",
            "ИНН компании: [INN_1]",
        ),
        (
            "ИНН 7712345671",
            "ИНН [INN_1]",
        ),
    ],
)
def test_inn_priority_over_phone(text, expected):
    masked_text, entities = mask_pii(text)

    assert masked_text == expected
    assert len(entities) == 1
    assert entities[0].kind == "inn"
    assert entities[0].placeholder == "[INN_1]"


def test_invalid_labeled_inn_is_not_masked_as_phone():
    text = "ИНН 7712345672"

    masked_text, entities = mask_pii(text)

    assert masked_text == text
    assert entities == []
    assert not contains_pii(text)
