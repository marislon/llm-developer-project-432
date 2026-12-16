import pytest

from app.core.config import settings
from app.rag.context import build_context
from app.schemas import CardDraft, CritiqueReport
from app.services import rag_pipeline as pipeline


@pytest.mark.asyncio
@pytest.mark.parametrize('critic_has_sources', [True, False])
@pytest.mark.parametrize(
    ('references', 'confidence', 'existing', 'expected_attempts', 'expected_status'),
    [
        (['c1'], 0.9, {'c1'}, 1, 'done'),
        (['fake'], 0.9, {'c1', 'fake'}, 3, None),
        (['fake', 'c1'], 0.9, {'c1'}, 2, 'done'),
        (['c1'], 0.3, {'c1'}, 1, 'needs_review'),
        (['c1'], 0.9, set(), 3, None),
    ],
)
async def test_pipeline_contract(
    monkeypatch, references, confidence, existing,
    expected_attempts, expected_status, critic_has_sources
):
    context = build_context([
        {'chunk_id': 'c1', 'text': 'Мощность 800 Вт.', 'metadata': {}, 'filename': 'spec.pdf'},
    ])
    security = {'blocked': False}
    prompts = []
    critic_calls = []

    async def retrieve(query, doc_ids=None):
        assert doc_ids == ['d1']
        return context, security

    async def run_agent(agent, prompt):
        if agent.name == 'Critic':
            critic_calls.append(prompt)
            return CritiqueReport(
                verdict='approve',
                sources=[{'chunk_id': 'c1'}] if critic_has_sources else [],
            )
        prompts.append(prompt)
        ref = references[min(len(prompts) - 1, len(references) - 1)]
        return CardDraft(
            title='Блендер', description='Мощность 800 Вт.', confidence=confidence,
            sources=[{'chunk_id': ref}],
        )

    monkeypatch.setattr(pipeline, 'retrieve_context_async', retrieve)
    monkeypatch.setattr(pipeline, 'run_agent', run_agent)
    monkeypatch.setattr(pipeline, '_existing', lambda ids: existing.intersection(ids))
    monkeypatch.setattr(settings, 'confidence_threshold', 0.7)

    if expected_status is None:
        with pytest.raises(pipeline.SourceValidationError):
            await pipeline.run_rag_pipeline('Блендер', ['d1'])
        assert not critic_calls
    else:
        draft, attempts, verdict, status, report = await pipeline.run_rag_pipeline(
            'Блендер', ['d1']
        )
        assert draft.sources[0].chunk_id == 'c1'
        assert attempts == expected_attempts
        assert verdict == 'approved'
        assert status == expected_status
        assert report is security
        assert len(critic_calls) == 1
    assert len(prompts) == expected_attempts
    if references[0] == 'fake':
        assert 'fake' in prompts[1]

@pytest.mark.asyncio
@pytest.mark.parametrize('critic_ref', ['fake', 'c2'])
async def test_pipeline_rejects_invalid_critic_sources(
    monkeypatch, critic_ref
):
    context = build_context([
        {
            'chunk_id': chunk_id,
            'text': 'Product specification.',
            'metadata': {},
            'filename': 'spec.pdf',
        }
        for chunk_id in ['c1', 'c2']
    ])

    async def retrieve(query, doc_ids=None):
        return context, {'blocked': False}

    async def run_agent(agent, prompt):
        if agent.name == 'Critic':
            return CritiqueReport(
                verdict='approve',
                sources=[{'chunk_id': critic_ref}],
            )
        return CardDraft(
            title='Blender',
            description='Power 800 W.',
            confidence=0.9,
            sources=[{'chunk_id': 'c1'}],
        )

    monkeypatch.setattr(
        pipeline, 'retrieve_context_async', retrieve
    )
    monkeypatch.setattr(pipeline, 'run_agent', run_agent)
    monkeypatch.setattr(
        pipeline, '_existing', lambda ids: {'c1'}.intersection(ids)
    )

    with pytest.raises(pipeline.SourceValidationError):
        await pipeline.run_rag_pipeline('Blender')
