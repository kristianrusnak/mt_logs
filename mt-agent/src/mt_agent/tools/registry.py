"""Tool registry. A new tool = one new file in this package, registered here."""
from __future__ import annotations

from collections.abc import Callable

_TOOLS: dict[str, Callable] = {}


def register(name: str):
    def deco(fn: Callable) -> Callable:
        _TOOLS[name] = fn
        return fn

    return deco


def all_tools() -> list[Callable]:
    return list(_TOOLS.values())
