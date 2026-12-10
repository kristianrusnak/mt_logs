"""Tree storage. `open_store(url)` returns the backend for the URL scheme (`store.url` in the config)."""
from __future__ import annotations

from collections.abc import Callable

from mt_agent.store.base import Store

_BACKENDS: dict[str, Callable[[str], Store]] = {}


def register_backend(scheme: str, factory: Callable[[str], Store]) -> None:
    """Make `open_store("<scheme>:...")` use `factory(url)`. A new backend (remote SQL, ...) is one class plus this call."""
    _BACKENDS[scheme] = factory


def open_store(url: str) -> Store:
    scheme = url.partition(":")[0]
    if scheme not in _BACKENDS:
        raise ValueError(f"no store backend for {url!r}; registered schemes: {sorted(_BACKENDS)}")
    return _BACKENDS[scheme](url)


from mt_agent.store.sqlite import SqliteStore  # noqa: E402  (registers itself)

__all__ = ["SqliteStore", "Store", "open_store", "register_backend"]
