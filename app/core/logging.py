import logging

import structlog

from app.security.pii import mask_pii


def mask_log_pii(logger, method_name, event_dict):
    """Mask textual log fields before rendering; omit raw tracebacks."""
    def clean(value):
        if isinstance(value, str):
            return mask_pii(value).masked_text
        if isinstance(value, dict):
            return {clean(key): clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, BaseException):
            return type(value).__name__
        return value

    try:
        return clean({
            key: value for key, value in event_dict.items()
            if key not in ("exc_info", "stack_info", "exception")
        })
    except Exception:  # noqa: BLE001
        return {"event": "log_redaction_failed"}


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            mask_log_pii,
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )


def get_logger(name: str = "", **kwargs):
    return structlog.get_logger(name, **kwargs)
