"""Where windows come from. v1 replays dataset files; a live source plugs in here later."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from mt_agent.schemas.models import Window


class LogSource(ABC):
    @abstractmethod
    def windows(self) -> Iterator[Window]:
        """Yield windows in time order."""

    @abstractmethod
    def raw_lines(self, window_id: str, before: int = 0, after: int = 0) -> list[str]:
        """Raw lines of a window plus surrounding context (no tool uses it now; replayed dataset windows have none)."""
