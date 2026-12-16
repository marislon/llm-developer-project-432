from typing import Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    field_validator,
    model_validator,
)


class SupplierFacts(BaseModel):
    """Результат extractor-агента: структурированные факты из текста поставщика."""

    product_name: str = Field(
        default="",
        description="Название товара из текста поставщика"
    )
    characteristics: dict[str, str] = Field(
        default_factory=dict,
        description="Характеристики: ключ-значение",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Что не найдено в тексте поставщика",
    )


class Seo(BaseModel):
    """SEO-метаданные карточки товара."""

    title: str = Field(
        default="",
        max_length=60,
        validation_alias=AliasChoices("title", "meta_title"),
    )
    description: str = Field(
        default="",
        max_length=160,
        validation_alias=AliasChoices(
            "description", "meta_description"
        ),
    )
    keywords: list[str] = Field(default_factory=list)

    @property
    def meta_title(self) -> str:
        return self.title

    @property
    def meta_description(self) -> str:
        return self.description


class SourceRef(BaseModel):
    """Ссылка на источник информации о товаре."""

    chunk_id: str | None = Field(
        default=None,
        min_length=1,
        validation_alias=AliasChoices(
            "chunk_id", "fragment_id"
        ),
    )
    doc_id: str = ""
    page: int | None = None
    score: float | None = None

    url: str | None = Field(default=None, min_length=1)
    description: str | None = None

    @property
    def fragment_id(self) -> str | None:
        return self.chunk_id

    @model_validator(mode="after")
    def check_source(self):
        if not self.url and not self.chunk_id:
            raise ValueError(
                "Источник должен содержать url или chunk_id"
            )

        return self


# Обратная совместимость с существующим кодом.
SeoBlock = Seo
SourceReference = SourceRef


class CardDraft(BaseModel):
    """Результат generator-агента: черновик карточки товара."""

    title: str = Field(
        max_length=60,
        description="Заголовок карточки, до 60 символов",
    )
    description: str = Field(
        description="Описание на 3-4 предложения"
    )
    characteristics: dict[str, str] = Field(
        default_factory=dict
    )
    benefits: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Характеристики, отсутствующие в данных поставщика",
    )
    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Уверенность модели в достоверности карточки",
    )
    seo: Seo = Field(
        default_factory=Seo,
        description="SEO-метаданные карточки товара",
    )
    sources: list[SourceRef] = Field(
        default_factory=list,
        description="Источники информации о товаре",
    )

    @field_validator("seo", mode="before")
    @classmethod
    def normalize_seo(cls, value):
        return {} if value is None else value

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
    sources: list[SourceRef] = Field(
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
            raise ValueError(
                "Обоснование не должно быть пустым"
            )
        return value
