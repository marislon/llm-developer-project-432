import pytest

from app.schemas import SourceReference
from app.services.metrics import (
    characteristics_accuracy,
    citation_accuracy,
    normalize_value,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("800 Вт", "800 вт"),
        ("800Вт", "800 вт"),
        ("1,5 л", "1.5 л"),
        ("1.5 Л", "1.5 л"),
        ("24  месяца", "24 месяца"),
        ("Сталь / пластик", "сталь/пластик"),
        (" Графитовый ", "графитовый"),
        ("220 В, 50 Гц", "220 в, 50 гц"),
        ("1,2 кг", "1.2 кг"),
        ("BLD-800", "bld-800"),
        ("", ""),
    ],
)
def test_normalize_value(value, expected):
    assert normalize_value(value) == expected


def test_normalize_value_preserves_differences():
    assert normalize_value("800 Вт") != normalize_value("850 Вт")
    assert normalize_value("1,5 л") != normalize_value("1,7 л")
    assert normalize_value("800 Вт") != normalize_value("800 кг")

def test_characteristics_accuracy_full_match():
    expected = {
        "Мощность": "800 Вт",
        "Объём": "1,5 л",
    }
    actual = {
        "мощность": "800Вт",
        "ОБЪЁМ": "1.5 Л",
    }

    assert characteristics_accuracy(expected, actual) == 1.0


def test_characteristics_accuracy_partial_match():
    expected = {
        "Мощность": "800 Вт",
        "Объём": "1,5 л",
        "Гарантия": "24 месяца",
        "Цвет": "графитовый",
    }
    actual = {
        "Мощность": "800Вт",
        "Объём": "1.5 л",
        "Гарантия": "12 месяцев",
    }

    assert characteristics_accuracy(expected, actual) == 0.5


def test_characteristics_accuracy_no_match():
    expected = {"Мощность": "800 Вт"}
    actual = {"Мощность": "500 Вт"}

    assert characteristics_accuracy(expected, actual) == 0.0


def test_characteristics_accuracy_extra_fields():
    expected = {"Мощность": "800 Вт"}
    actual = {
        "Мощность": "800 Вт",
        "Цвет": "белый",
    }

    assert characteristics_accuracy(expected, actual) == 1.0


def test_characteristics_accuracy_empty_actual():
    expected = {"Мощность": "800 Вт"}

    assert characteristics_accuracy(expected, {}) == 0.0


def test_characteristics_accuracy_empty_expected():
    assert characteristics_accuracy({}, {}) is None

@pytest.fixture
def source_probes():
    return {
        "Мощность": {
            "page": 1,
            "text_contains": "800 Вт",
        },
        "Гарантия": {
            "page": 2,
            "text_contains": "24 месяца",
        },
    }


@pytest.fixture
def citation_fragments():
    return [
        {
            "id": "fragment-1",
            "document_id": "document-1",
            "page": 1,
            "text": "Мощность: 800Вт",
        },
        {
            "id": "fragment-2",
            "document_id": "document-1",
            "page": 2,
            "text": "Гарантия: 24 месяца",
        },
    ]

def test_citation_accuracy_full_match(
    source_probes,
    citation_fragments,
):
    sources = [
        SourceReference(
            fragment_id="fragment-1",
            description="Мощность: 800 Вт",
        ),
        SourceReference(
            fragment_id="fragment-2",
            description="Гарантия: 24 месяца",
        ),
    ]

    assert citation_accuracy(
        source_probes,
        sources,
        citation_fragments,
        "document-1",
    ) == 1.0


def test_citation_accuracy_partial_match(
    source_probes,
    citation_fragments,
):
    sources = [
        SourceReference(
            fragment_id="fragment-1",
            description="Мощность: 800 Вт",
        ),
    ]

    assert citation_accuracy(
        source_probes,
        sources,
        citation_fragments,
        "document-1",
    ) == 0.5

def test_citation_accuracy_unknown_fragment(
    source_probes,
    citation_fragments,
):
    sources = [
        SourceReference(
            fragment_id="unknown-fragment",
            description="Мощность: 800 Вт",
        ),
    ]

    assert citation_accuracy(
        source_probes,
        sources,
        citation_fragments,
        "document-1",
    ) == 0.0

def test_citation_accuracy_wrong_page(
    source_probes,
    citation_fragments,
):
    citation_fragments[0]["page"] = 3

    sources = [
        SourceReference(
            fragment_id="fragment-1",
            description="Мощность: 800 Вт",
        ),
    ]

    assert citation_accuracy(
        source_probes,
        sources,
        citation_fragments,
        "document-1",
    ) == 0.0

def test_citation_accuracy_wrong_document(
    source_probes,
    citation_fragments,
):
    citation_fragments[0]["document_id"] = "document-2"

    sources = [
        SourceReference(
            fragment_id="fragment-1",
            description="Мощность: 800 Вт",
        ),
    ]

    assert citation_accuracy(
        source_probes,
        sources,
        citation_fragments,
        "document-1",
    ) == 0.0

def test_citation_accuracy_wrong_text(
    source_probes,
    citation_fragments,
):
    citation_fragments[0]["text"] = "Мощность: 500 Вт"

    sources = [
        SourceReference(fragment_id="fragment-1"),
    ]

    assert citation_accuracy(
        source_probes,
        sources,
        citation_fragments,
        "document-1",
    ) == 0.0

def test_citation_accuracy_without_page(
    citation_fragments,
):
    source_probes = {
        "Мощность": {
            "page": None,
            "text_contains": "800 Вт",
        },
    }

    sources = [
        SourceReference(fragment_id="fragment-1"),
    ]

    assert citation_accuracy(
        source_probes,
        sources,
        citation_fragments,
        "document-1",
    ) == 1.0

def test_citation_accuracy_duplicate_sources(
    source_probes,
    citation_fragments,
):
    sources = [
        SourceReference(fragment_id="fragment-1"),
        SourceReference(fragment_id="fragment-1"),
    ]

    assert citation_accuracy(
        source_probes,
        sources,
        citation_fragments,
        "document-1",
    ) == 0.5

def test_citation_accuracy_empty_sources(
    source_probes,
    citation_fragments,
):
    assert citation_accuracy(
        source_probes,
        [],
        citation_fragments,
        "document-1",
    ) == 0.0

def test_citation_accuracy_empty_probes():
    assert citation_accuracy(
        {},
        [],
        [],
        "document-1",
    ) is None
