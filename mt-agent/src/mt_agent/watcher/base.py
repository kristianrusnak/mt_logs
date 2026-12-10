"""EW: watches for log structures never seen before. Stub, behavior not designed yet."""
from __future__ import annotations

from abc import ABC, abstractmethod

from mt_agent.schemas.models import NoveltyReport, Window


class Watcher(ABC):
    @abstractmethod
    def inspect(self, window: Window) -> NoveltyReport:
        ...
