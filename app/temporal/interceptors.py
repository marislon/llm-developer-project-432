from structlog.contextvars import bind_contextvars, reset_contextvars
from temporalio.converter import PayloadConverter
from temporalio.worker import (
    ActivityInboundInterceptor,
    ExecuteActivityInput,
    ExecuteWorkflowInput,
    Interceptor,
    StartActivityInput,
    WorkflowInboundInterceptor,
    WorkflowInterceptorClassInput,
    WorkflowOutboundInterceptor,
)


class ContextActivityInterceptor(ActivityInboundInterceptor):
    async def execute_activity(
        self,
        input: ExecuteActivityInput,
    ):
        context = {}

        for key in ("request_id", "job_id"):
            payload = input.headers.get(key)

            if payload is not None:
                context[key] = PayloadConverter.default.from_payload(
                    payload,
                    str,
                )

        tokens = bind_contextvars(**context)

        try:
            return await super().execute_activity(input)
        finally:
            reset_contextvars(**tokens)

class ContextWorkflowOutboundInterceptor(WorkflowOutboundInterceptor):
    def __init__(
        self,
        next: WorkflowOutboundInterceptor,
        context: dict[str, str],
    ):
        super().__init__(next)
        self.context = context

    def start_activity(self, input: StartActivityInput):
        headers = dict(input.headers)

        for key, value in self.context.items():
            headers[key] = PayloadConverter.default.to_payload(value)

        input.headers = headers

        return super().start_activity(input)

class ContextWorkflowInboundInterceptor(WorkflowInboundInterceptor):
    def __init__(self, next: WorkflowInboundInterceptor):
        super().__init__(next)
        self.context: dict[str, str] = {}

    def init(self, outbound: WorkflowOutboundInterceptor):
        super().init(
            ContextWorkflowOutboundInterceptor(
                outbound,
                self.context,
            )
        )

    async def execute_workflow(self, input: ExecuteWorkflowInput):
        if input.type.__name__ == "DocumentCardWorkflow":
            if len(input.args) >= 3:
                self.context["job_id"] = str(input.args[2])

            if len(input.args) >= 4 and input.args[3] is not None:
                self.context["request_id"] = str(input.args[3])

        return await super().execute_workflow(input)

class ContextInterceptor(Interceptor):
    def intercept_activity(
        self,
        next: ActivityInboundInterceptor,
    ) -> ActivityInboundInterceptor:
        return ContextActivityInterceptor(next)

    def workflow_interceptor_class(
        self,
        input: WorkflowInterceptorClassInput,
    ) -> type[WorkflowInboundInterceptor]:
        return ContextWorkflowInboundInterceptor
