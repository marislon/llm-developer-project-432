from unittest.mock import Mock

import numpy as np
import pytest

from app.core.config import Settings, settings
from app.rag.embedder import embed_documents, embed_query
from app.services import embeddings


def test_dimension_aliases():
    assert Settings(_env_file=None, embed_dim=768).embedding_dimension == 768
    assert Settings(_env_file=None, embedding_dimension=128).embed_dim == 128


def test_shared_model_and_task_specific_encoding(monkeypatch):
    model = Mock()
    model.encode_document.return_value = np.zeros((2, 768))
    model.encode_query.return_value = np.zeros(768)
    factory = Mock(return_value=model)
    monkeypatch.setattr(embeddings, '_model', None)
    monkeypatch.setattr(embeddings, 'SentenceTransformer', factory)
    monkeypatch.setattr(settings, 'embed_dim', 768)

    assert embed_documents([]) == []
    factory.assert_not_called()
    assert len(embed_documents(['first', 'second'])) == 2
    assert len(embed_query('query')) == 768
    factory.assert_called_once()
    model.encode_document.assert_called_once_with(
        ['first', 'second'], batch_size=settings.embedding_batch_size,
        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
    )
    model.encode_query.assert_called_once_with(
        'query', normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False,
    )


def test_wrong_dimension_rejected(monkeypatch):
    model = Mock()
    model.encode_document.return_value = np.zeros((1, 3))
    model.encode_query.return_value = np.zeros(3)
    monkeypatch.setattr(embeddings, '_model', model)
    monkeypatch.setattr(settings, 'embed_dim', 768)
    with pytest.raises(ValueError, match='Unexpected embedding dimension'):
        embed_documents(['document'])
    with pytest.raises(ValueError, match='Unexpected embedding dimension'):
        embed_query('query')
