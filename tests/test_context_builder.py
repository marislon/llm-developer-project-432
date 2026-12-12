from app.services.context_builder import build_context


def test_build_context_basic():
    fragments = [
        {
            "id": "frag-001",
            "document_id": "doc-001",
            "ord": 0,
            "page": 1,
            "section": "Характеристики",
            "text": "Мощность: 2200 Вт.",
        },
        {
            "id": "frag-002",
            "document_id": "doc-001",
            "ord": 1,
            "page": 1,
            "section": "Характеристики",
            "text": "Объём: 1,7 л.",
        },
    ]

    result = build_context(fragments)

    assert result.fragment_ids == ["frag-001", "frag-002"]

    assert "[fragment_id: frag-001]" in result.text
    assert "[fragment_id: frag-002]" in result.text

    assert "Мощность: 2200 Вт." in result.text
    assert "Объём: 1,7 л." in result.text

    assert result.size == len(result.text)
    assert result.size <= 6000

def test_build_context_removes_duplicates():
    fragment = {
        "id": "frag-001",
        "document_id": "doc-001",
        "ord": 0,
        "text": "Мощность: 2200 Вт.",
    }

    fragments = [
        fragment,
        {
            **fragment,
            "text": "Другой текст.",
        },
        {
            **fragment,
            "id": "frag-002",
            "ord": 1,
            "text": "Мощность:   2200\nВт.",
        },
        {
            **fragment,
            "id": "frag-003",
            "ord": 2,
            "text": "Объём: 1,7 л.",
        },
    ]

    result = build_context(fragments)

    assert result.fragment_ids == ["frag-001", "frag-003"]
    assert result.text.count("Мощность:") == 1
    assert "Другой текст." not in result.text
    assert "Объём: 1,7 л." in result.text

def test_build_context_respects_size_limit():
    fragments = [
        {
            "id": "frag-001",
            "document_id": "doc-001",
            "ord": 0,
            "text": "Мощность: 2200 Вт.",
        },
        {
            "id": "frag-002",
            "document_id": "doc-001",
            "ord": 1,
            "text": "A" * 500,
        },
        {
            "id": "frag-003",
            "document_id": "doc-001",
            "ord": 2,
            "text": "Объём: 1,7 л.",
        },
    ]

    result = build_context(fragments, max_chars=200)

    assert result.fragment_ids == ["frag-001", "frag-003"]
    assert result.size <= 200
    assert result.size == len(result.text)
    assert "[fragment_id: frag-002]" not in result.text
    assert "Мощность: 2200 Вт." in result.text
    assert "Объём: 1,7 л." in result.text

def test_build_context_empty_result():
    fragments = [
        {
            "id": "frag-001",
            "document_id": "doc-001",
            "ord": 0,
            "text": "   \n\t  ",
        },
        {
            "id": "frag-002",
            "document_id": "doc-001",
            "ord": 1,
            "text": "A" * 500,
        },
    ]

    for items in ([], fragments):
        result = build_context(items, max_chars=100)

        assert result.text == ""
        assert result.fragment_ids == []
        assert result.size == 0


def test_build_context_masks_pii():
    phone = "+7 (912) 345-67-89"
    email = "manager@example.com"
    fragments = [
        {
            "id": "frag-001",
            "document_id": "doc-001",
            "ord": 0,
            "text": f"Manager contacts: {phone}, {email}.",
        },
    ]

    result = build_context(fragments)

    assert result.fragment_ids == ["frag-001"]
    assert "345-67-89" not in result.text
    assert email not in result.text
    assert len(result.pii_findings) >= 2
    findings_repr = repr(result.pii_findings)
    assert "345-67-89" not in findings_repr
    assert email not in findings_repr


def test_build_context_clean_text_not_changed():
    fragments = [
        {
            "id": "frag-001",
            "document_id": "doc-001",
            "ord": 0,
            "text": "Model AB-1234, power 2200 W, price 12990 rub.",
        },
    ]

    result = build_context(fragments)

    assert "Model AB-1234, power 2200 W, price 12990 rub." in result.text
    assert result.pii_findings == []

def test_build_context_masks_pii_in_metadata():
    phone = "+7 (912) 345-67-89"
    email = "manager@example.com"

    fragments = [
        {
            "id": "frag-001",
            "document_id": "doc-001",
            "ord": 0,
            "section": f"Контакты: {phone}",
            "article": "AB-1234",
            "brand": f"Supplier: {email}",
            "text": "Мощность: 2200 Вт.",
        },
    ]

    result = build_context(fragments)

    assert result.fragment_ids == ["frag-001"]
    assert phone not in result.text
    assert email not in result.text
    assert "[PHONE_1]" in result.text
    assert "[EMAIL_1]" in result.text
    assert "AB-1234" in result.text
    assert "Мощность: 2200 Вт." in result.text
    assert len(result.pii_findings) == 2
    assert result.size == len(result.text)

    findings_repr = repr(result.pii_findings)
    assert phone not in findings_repr
    assert email not in findings_repr

def test_build_context_preserves_existing_pii_placeholders():
    fragments = [
        {
            "id": "frag-001",
            "document_id": "doc-001",
            "ord": 0,
            "section": "Контакты: [PHONE_1]",
            "brand": "Supplier: [EMAIL_1]",
            "text": "Manager: [PHONE_2]. Power: 2200 W.",
        },
    ]

    result = build_context(fragments)

    assert result.fragment_ids == ["frag-001"]
    assert "Контакты: [PHONE_1]" in result.text
    assert "Supplier: [EMAIL_1]" in result.text
    assert "Manager: [PHONE_2]. Power: 2200 W." in result.text
    assert result.pii_findings == []
    assert result.size == len(result.text)

def test_build_context_does_not_mutate_input_fragments():
    fragment = {
        "id": "frag-001",
        "document_id": "doc-001",
        "ord": 0,
        "section": "Contacts: +7 (912) 345-67-89",
        "brand": "Supplier: manager@example.com",
        "text": "Manager: manager@example.com. Power: 2200 W.",
    }

    original = fragment.copy()
    fragments = [fragment]

    result = build_context(fragments)

    assert fragments == [original]
    assert fragment == original

    assert "+7 (912) 345-67-89" not in result.text
    assert "manager@example.com" not in result.text
    assert len(result.pii_findings) == 3
