"""Use the same prepared rank-local service on both sides of a comparison."""

from contextlib import contextmanager
from contextvars import ContextVar
import os


_features = ContextVar("k5_formal_features", default=None)


def enabled(name):
    selected = _features.get()
    if selected is not None:
        return name in selected
    return os.getenv(name) == "1"


@contextmanager
def request_features(selected):
    token = _features.set(None if selected is None else frozenset(selected))
    try:
        yield
    finally:
        _features.reset(token)
