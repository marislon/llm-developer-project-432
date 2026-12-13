import pytest
from structlog.testing import capture_logs

from app.core.logging import get_logger, mask_log_pii


@pytest.mark.parametrize("contact", ["+375 (29) 123-45-67", "supplier@example.com"])
def test_log_masks_nested_contacts(contact):
    with capture_logs(processors=[mask_log_pii]) as logs:
        get_logger().info("supplier", data={"contacts": [contact]})
    assert contact not in str(logs)
    assert logs[0]["data"]["contacts"][0] in ("[PHONE_1]", "[EMAIL_1]")


def test_log_omits_raw_traceback():
    contact = "supplier@example.com"
    with capture_logs(processors=[mask_log_pii]) as logs:
        try:
            raise ValueError(contact)
        except ValueError:
            get_logger().exception("failure", error=contact)
    assert contact not in str(logs)
    assert "exc_info" not in logs[0]
    assert logs[0]["error"] == "[EMAIL_1]"
