import asyncio
from time import perf_counter

from agents import RunHooks
from structlog.contextvars import get_contextvars

from app.core.logging import get_logger
from app.llm.pricing import calculate_cost
from app.repositories.llm_calls import record_llm_call

log = get_logger(__name__)


class LLMCallHooks(RunHooks):
    """Collect metrics for individual LLM calls."""

    def __init__(self) -> None:
        self._started_at: float | None = None

    async def on_llm_start(
        self,
        context,
        agent,
        system_prompt,
        input_items,
    ) -> None:
        self._started_at = perf_counter()

    async def on_llm_end(
        self,
        context,
        agent,
        response,
    ) -> None:
        if self._started_at is None:
            return

        duration_ms = int(
            (perf_counter() - self._started_at) * 1000
        )

        self._started_at = None

        job_id = get_contextvars().get("job_id")

        try:
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

            cost = calculate_cost(
                model=agent.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )


        except Exception as exc:  # noqa: BLE001
            log.error(
                "llm_call_metrics_failed",
                agent=agent.name,
                model=agent.model,
                job_id=job_id,
                error_type=type(exc).__name__,
            )
            return

        try:
            await asyncio.to_thread(
                record_llm_call,
                job_id=job_id,
                model=agent.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=cost,
                duration_ms=duration_ms,
            )


        except Exception as exc:  # noqa: BLE001
            log.error(
                "llm_call_record_failed",
                agent=agent.name,
                model=agent.model,
                job_id=job_id,
                error_type=type(exc).__name__,
            )

        log.info(
            "llm_call_completed",
            agent=agent.name,
            model=agent.model,
            job_id=job_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=str(cost),
            duration_ms=duration_ms,
        )
