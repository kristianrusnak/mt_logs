from mt_agent.schemas.models import NoveltyReport, Window
from mt_agent.watcher.base import Watcher


class NoopWatcher(Watcher):
    """Always reports nothing new."""

    def inspect(self, window: Window) -> NoveltyReport:
        return NoveltyReport()
