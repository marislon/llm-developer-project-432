"""Public embedding interface backed by the shared local model."""

from app.services.embeddings import embed_documents, embed_query

__all__ = ["embed_documents", "embed_query"]
