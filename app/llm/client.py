"""LLM-клиент как слой: обёртка над OpenAI Agents SDK с таймаутом и ретраями.

Единственное место в приложении, которое знает про LLM API:
retry-политика, таймаут, различие ошибок 429/5xx/4xx — всё здесь.
Сервисы вызывают run_agent() и не знают про провайдера.
"""
import asyncio
import inspect
import random

from agents import (
    Agent,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.core.config import settings
from app.core.logging import get_logger
from app.llm.hooks import LLMCallHooks

log = get_logger(__name__)

_client_configured = False
_request_lock = asyncio.Lock()
_last_request_started: float | None = None


async def _wait_for_request_slot() -> None:
    """Соблюдать минимальный интервал между запусками агентов."""
    global _last_request_started

    interval = settings.llm_min_request_interval_s

    if interval <= 0:
        return

    async with _request_lock:
        loop = asyncio.get_running_loop()

        if _last_request_started is not None:
            elapsed = loop.time() - _last_request_started
            delay = interval - elapsed

            if delay > 0:
                await asyncio.sleep(delay)

        _last_request_started = loop.time()


def setup_llm() -> None:
    """Инициализация OpenAI-compatible клиента (LM Studio / OpenRouter / Z.ai).

    Вызывается один раз на процесс. Идемпотентна.
    """
    global _client_configured

    if _client_configured:
        return

    client = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_s,
        max_retries=0,
    )

    set_default_openai_client(client)
    set_default_openai_api("chat_completions")
    set_tracing_disabled(True)

    _client_configured = True


def _retryable(exc: Exception) -> bool:
    """Ретраим только транспортные и серверные ошибки: 429, 5xx, таймаут, сеть.

    4xx (кроме 429) — ошибка запроса, повтор бессмыслен.
    """
    if isinstance(exc, (APIConnectionError, APITimeoutError, TimeoutError)):
        return True

    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500

    return False


async def run_agent(agent: Agent, prompt: str):
    """Запустить агента с ретраями: экспоненциальная задержка + jitter."""
    setup_llm()

    max_retries = settings.llm_max_retries

    for attempt in range(1, max_retries + 1):
        try:
            await _wait_for_request_slot()

            parameters = inspect.signature(Runner.run).parameters

            supports_hooks = (
                    "hooks" in parameters
                    or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            )
            )

            run_kwargs = {}

            if supports_hooks:
                run_kwargs["hooks"] = LLMCallHooks()

            result = await asyncio.wait_for(
                Runner.run(agent, prompt, **run_kwargs),
                timeout=settings.llm_timeout_s,
            )

            log.info(
                "llm_agent_completed",
                agent=agent.name,
                model=getattr(agent, "model", None),
                attempt=attempt,
            )

            return result.final_output

        except Exception as exc:
            if attempt == max_retries or not _retryable(exc):
                log.error(
                    "llm_call_failed",
                    agent=agent.name,
                    attempt=attempt,
                    error_type=type(exc).__name__,
                )
                raise

            delay = min(2**attempt * 0.5, 8.0) * (
                1 + random.random() * 0.25
            )

            log.warning(
                "llm_call_retry",
                agent=agent.name,
                attempt=attempt,
                delay_s=round(delay, 2),
                error_type=type(exc).__name__,
            )

            await asyncio.sleep(delay)
