"""DSPy adapter based on wrapping modules/callables."""

from __future__ import annotations

from ._common import called_model, scoped_metadata, sync_around, textify, wrap_method
from ..core.client import get_client


def instrument(*, module=None, sdk_client=None, framework: str = "dspy", **metadata):
    if module is None:
        return DSPyMonitor(sdk_client=sdk_client, framework=framework, **metadata)
    return wrap_module(module, sdk_client=sdk_client, framework=framework, **metadata)


class DSPyMonitor:
    def __init__(self, *, sdk_client=None, framework: str = "dspy", **metadata):
        self.sdk = sdk_client or get_client()
        self.framework = framework
        self.metadata = metadata

    def wrap(self, module):
        return wrap_module(module, sdk_client=self.sdk, framework=self.framework, **self.metadata)


def wrap_module(module, *, sdk_client=None, framework: str = "dspy", **metadata):
    sdk = sdk_client or get_client()

    def before(args, kwargs, fw):
        from ._common import extract_attachments_from_value
        attachments = extract_attachments_from_value(kwargs) + extract_attachments_from_value(args)
        text = textify({key: value for key, value in kwargs.items() if isinstance(value, str)} or args)
        called = called_model(_models, module, kwargs)
        sdk.scan_prompt(text, attachments=attachments, enforce=sdk.config.mode == "sync", framework=fw, **{**scoped_metadata(metadata), **called})
        return called

    def after(result, fw, called):
        text = _prediction_text(result)
        if text:
            sdk.scan_response(text, enforce=sdk.config.mode == "sync", framework=fw, **{**scoped_metadata(metadata), **called})

    # `Module.__call__` runs `forward`, so scanning here covers both the module and the returned
    # wrapper without recording each prompt twice.
    for method in ("forward", "aforward"):
        wrap_method(module, method, sync_around(before, after, framework))
    return DSPyModuleWrapper(module, before=before, after=after, framework=framework)


def _models(module, kwargs):
    """The LM of each predictor in the module, chosen as DSPy does: the call's own, the predictor's, the configured one."""
    if kwargs.get("lm") is not None:
        return [kwargs["lm"].model]
    from dspy import settings

    return [getattr(predictor.lm or settings.lm, "model", None) for predictor in module.predictors()]


def _prediction_text(result) -> str:
    """A Prediction's output fields, without its repr."""
    to_dict = getattr(result, "toDict", None)
    if callable(to_dict):
        return "\n".join(part for part in (textify(value) for value in to_dict().values()) if part)
    return textify(result)


class DSPyModuleWrapper:
    def __init__(self, target, *, before, after, framework: str):
        self._target = target
        self._before = before
        self._after = after
        self._framework = framework

    def __getattr__(self, name):
        return getattr(self._target, name)

    def __call__(self, *args, **kwargs):
        if hasattr(self._target, "forward"):  # scanned by the wrapped forward
            return self._target(*args, **kwargs)
        return sync_around(self._before, self._after, self._framework)(self._target)(*args, **kwargs)
