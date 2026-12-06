import importlib

import pytest

from app.agents import prompts
from app.core.config import settings


@pytest.fixture(autouse=True)
def _restore_prompts():
    original = settings.llm_disable_thinking
    yield
    settings.llm_disable_thinking = original
    importlib.reload(prompts)


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        (True, {"thinking": {"type": "disabled"}}),
        (False, None),
    ],
)
def test_thinking_flag_controls_extra_body(flag, expected):
    settings.llm_disable_thinking = flag
    importlib.reload(prompts)

    assert prompts._MODEL_SETTINGS.extra_body == expected
    assert prompts.extractor_agent.model_settings.extra_body == expected
    assert prompts.generator_agent.model_settings.extra_body == expected
    assert prompts.judge_agent.model_settings.extra_body == expected
