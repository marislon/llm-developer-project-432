from pydantic import BaseModel, Field

from app.schemas.cards import CardDraft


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
