from mt_agent.detector.base import Detector
from mt_agent.schemas.models import Window


class NoopDetector(Detector):
    def score(self, window: Window) -> float | None:
        return None
