"""Tracing and logging for ShotwrightAI, on mg-agentkit's Langfuse wrapper and JSON logging."""

from agentkit.observability import Tracer, build_tracer, configure_logging

from shotwright.config import Settings

APP_NAME = "shotwright"


def build_app_tracer(settings: Settings) -> Tracer:
    """Return a tracer tagging every trace `app:shotwright` (a no-op without Langfuse keys)."""
    return build_tracer(settings, app_name=APP_NAME)


def setup_logging(settings: Settings, *, json_output: bool = True) -> None:
    """Send ShotwrightAI's and agentkit's logs through one handler at `LOG_LEVEL`."""
    configure_logging(APP_NAME, settings.log_level, json_output=json_output)


__all__ = ["APP_NAME", "build_app_tracer", "setup_logging"]
