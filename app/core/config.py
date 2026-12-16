from decimal import Decimal

from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelPricing(BaseModel):
    input_per_million: Decimal = Field(ge=0)
    output_per_million: Decimal = Field(ge=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:3b"
    llm_cheap_model: str = "qwen2.5:3b"
    llm_disable_thinking: bool = False
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    llm_pricing: dict[str, ModelPricing] = Field(
        default_factory=lambda: {
            "qwen2.5:3b": ModelPricing(
                input_per_million=Decimal(0),
                output_per_million=Decimal(0),
            ),
            "qwen3:4b": ModelPricing(
                input_per_million=Decimal(0),
                output_per_million=Decimal(0),
            ),
        }
    )

    database_url: str = "postgresql://card:card@127.0.0.1:5435/card"

    temporal_host: str = "localhost:7233"
    temporal_task_queue: str = "card-queue"

    llm_timeout_s: float = 120.0
    llm_max_retries: int = 3
    llm_min_request_interval_s: float = Field(default=0.0, ge=0.0)
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    embedding_model: str = "google/embeddinggemma-300m"
    embed_dim: int = Field(
        default=768, gt=0,
        validation_alias=AliasChoices("embed_dim", "embedding_dimension"),
    )
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=32, gt=0)
    search_similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)

    suspicious_chunk_limit: int = Field(default=2, ge=0)

    @property
    def embedding_dimension(self) -> int:
        return self.embed_dim


settings = Settings()
