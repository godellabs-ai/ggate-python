"""OpenTelemetry instrumentor entry point: Gate rides along with ``opentelemetry-instrument``.

Platforms that start agents with OpenTelemetry auto-instrumentation (AgentCore Runtime's
``["opentelemetry-instrument", "main.py"]`` entry point, the AWS Distro for OpenTelemetry, any
``opentelemetry-instrument python app.py`` command) load every installed
``opentelemetry_instrumentor`` entry point. With ``ggate`` installed, this one installs Gate's
model-client hooks too, but only when ``GGATE_AUTO_INSTRUMENT=true``: installing the SDK alone
changes nothing.
"""

from __future__ import annotations

from typing import Collection

try:
    from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
except ImportError:  # pragma: no cover - only loaded by opentelemetry-instrument
    BaseInstrumentor = object  # type: ignore[assignment,misc]


class GgateInstrumentor(BaseInstrumentor):  # type: ignore[misc,valid-type]
    def instrumentation_dependencies(self) -> Collection[str]:
        return []

    def _instrument(self, **kwargs) -> None:
        from . import install_from_env

        install_from_env()

    def _uninstrument(self, **kwargs) -> None:
        # Hooks stay for the life of the process; there is nothing to undo safely mid-flight.
        pass
