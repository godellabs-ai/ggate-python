"""Installed on PYTHONPATH by ``ggate-instrument``: start Gate's hooks, then chain to the next
``sitecustomize`` on the path (an OpenTelemetry or platform one), so neither replaces the other."""

import importlib.machinery
import importlib.util
import os
import sys


def _start():
    try:
        from ggate.autoinstrument import install_from_env

        install_from_env()
    except Exception as exc:  # noqa: BLE001 - never stop the program from starting
        print(f"ggate: auto-instrumentation did not start: {exc}", file=sys.stderr)


def _chain():
    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.origin == os.path.abspath(__file__) or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["sitecustomize"] = module
    spec.loader.exec_module(module)


_start()
_chain()
