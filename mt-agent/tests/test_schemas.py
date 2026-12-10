import pytest

from mt_agent.schemas.models import NoveltyReport, normalize_label
from mt_agent.watcher.noop import NoopWatcher


@pytest.mark.parametrize("raw,expected", [("normal", "normal"), ("abnormal", "abnormal"), ("anomaly", "abnormal")])
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


def test_normalize_label_rejects_unknown():
    with pytest.raises(ValueError):
        normalize_label("weird")


def test_noop_watcher_reports_nothing():
    from mt_agent.schemas.models import Window

    report = NoopWatcher().inspect(Window(id="w", dataset="bgl", raw_lines=["x"]))
    assert report == NoveltyReport() and report.novel_count == 0
