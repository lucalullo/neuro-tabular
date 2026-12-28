"""Opt-in, per-call isolation for the regression predict experiment."""

from contextlib import contextmanager
from contextvars import ContextVar

_REQUEST = ContextVar("nt230_requested_regression_memory", default=None)
_ACTIVE = ContextVar("nt230_active_regression_memory", default=None)


@contextmanager
def regression_predict_memory(mode):
    if mode != "bounded":
        raise ValueError("Invalid experimental regression prediction mode.")
    token = _REQUEST.set(mode)
    try:
        yield
    finally:
        _REQUEST.reset(token)


@contextmanager
def native_prediction_scope(estimator, native_type):
    mode = _REQUEST.get()
    if (
        mode is None
        or type(estimator) is not native_type
        or estimator.__dict__.get("device_") != "cpu"
    ):
        yield
        return
    token = _ACTIVE.set(mode)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def selected_mode():
    return _ACTIVE.get()
