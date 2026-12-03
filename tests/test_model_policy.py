from app.agents.prompts import (
    critic_agent,
    extractor_agent,
    generator_agent,
    judge_agent,
    rag_critic_agent,
    rag_generator_agent,
)
from app.core.config import settings


def test_agent_model_assignment():
    assert extractor_agent.model == settings.llm_cheap_model
    assert critic_agent.model == settings.llm_cheap_model
    assert rag_critic_agent.model == settings.llm_cheap_model
    assert judge_agent.model == settings.llm_cheap_model

    assert generator_agent.model == settings.llm_model
    assert rag_generator_agent.model == settings.llm_model
