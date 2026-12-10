"""External detector (embedder + anomaly model). Not built here; this is only the plug-in point."""
from __future__ import annotations

from abc import ABC, abstractmethod

from mt_agent.schemas.models import Window


class Detector(ABC):
    @abstractmethod
    def score(self, window: Window) -> float | None:
        """Anomaly score used as an optional hint for the agent, or None."""
