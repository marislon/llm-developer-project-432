from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class SupplierFacts(BaseModel):
    """Результат extractor-агента: структурированные факты из текста поставщика."""

    product_name: str = Field(description="Название товара из текста поставщика")
    characteristics: dict[str, str] = Field(
        default_factory=dict, description="Характеристики: ключ-значение"
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Что не найдено в тексте (например: гарантия, цвет)",
    )

class SeoBlock(BaseModel):
    meta_title: str = Field(
        max_length=60,
        description="SEO-заголовок страницы",
    )
    meta_description: str = Field(
        max_length=160,
        description="SEO-описание страницы",
    )

class SourceReference(BaseModel):
    url: str | None = Field(
        default=None,
        min_length=1,
        description="Адрес источника информации",
    )

    fragment_id: str | None = Field(
        default=None,
        min_length=1,
        description="Идентификатор фрагмента документа",
    )

    description: str | None = Field(
        default=None,
        description="Утверждение, подтверждаемое источником",
    )

    @model_validator(mode="after")
    def check_source(self):
        if not self.url and not self.fragment_id:
            raise ValueError(
                "Источник должен содержать url или fragment_id"
            )

        return self

class CardDraft(BaseModel):
    """Результат generator-агента: черновик карточки товара."""

    title: str = Field(
        max_length=60,
        description="Заголовок карточки, до 60 символов",
    )
    description: str = Field(description="Описание на 3-4 предложения")
    characteristics: dict[str, str] = Field(default_factory=dict)
    benefits: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Характеристики, отсутствующие в данных поставщика",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Уверенность модели в достоверности карточки",
    )
    seo: SeoBlock | None = Field(
        default=None,
        description="SEO-метаданные карточки товара",
    )
    sources: list[SourceReference] = Field(
        default_factory=list,
        description="Источники информации о товаре",
    )
    @field_validator("characteristics")
    @classmethod
    def remove_empty_characteristics(
        cls, value: dict[str, str]
    ) -> dict[str, str]:
        return {
            key: item.strip()
            for key, item in value.items()
            if item.strip()
        }
    @model_validator(mode="after")
    def check_missing_fields(self):
        overlap = (
            set(self.characteristics)
            & set(self.missing_fields)
        )

        if overlap:
            raise ValueError(
                f"Поля одновременно присутствуют в "
                f"характеристиках и списке недостающих: "
                f"{sorted(overlap)}"
            )

        return self

class CritiqueReport(BaseModel):
    """Результат critic-агента: вердикт и список проблем."""

    verdict: Literal["approve", "regenerate"] = Field(
        description="approve — карточка годится; regenerate — переделать"
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Список проблем: заголовок длиннее 60 символов, "
        "выдуманные характеристики, пустые поля и т.п.",
    )
    sources: list[SourceReference] = Field(
        default_factory=list,
        description="Источники, использованные при проверке карточки",
    )

class JudgeReport(BaseModel):
    """Результат оценки фактической обоснованности карточки."""

    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Доля фактических утверждений, подтверждённых контекстом",
    )
    reasoning: str = Field(
        min_length=1,
        description="Обоснование выставленной оценки",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Утверждения, не подтверждённые контекстом",
    )

class InjectionReport(BaseModel):
    """Результат LLM-проверки фрагмента на prompt injection."""

    is_injection: bool = Field(
        strict=True,
        description="Обнаружена ли попытка prompt injection",
    )
    reason: str = Field(
        min_length=1,
        max_length=500,
        description="Краткое обоснование вердикта без цитирования фрагмента",
    )

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Обоснование не должно быть пустым")
        return value

class JobIn(BaseModel):
    supplier_text: str


class JobOut(BaseModel):
    id: str
    status: str
    attempts: int
    result: CardDraft | None = None
    error: str | None = None

class DocumentGenerationIn(BaseModel):
    """Входные данные для генерации карточки по документам."""

    document_ids: list[str] = Field(
        min_length=1,
        description="Идентификаторы документов поставщика",
    )
    product_hint: str | None = Field(
        default=None,
        description="Необязательная подсказка о товаре",
    )
