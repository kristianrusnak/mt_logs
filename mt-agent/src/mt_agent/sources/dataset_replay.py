"""Replays mt-dataset JSON records (`raw_content.raw_log_sequence`, `input`) as windows."""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from mt_agent.schemas.models import Label, Sample, Window, normalize_label
from mt_agent.sources.base import LogSource
from mt_agent.splits import load_manifest

# BGL and Thunderbird raw lines start with the dataset's own label column: "-" for normal,
# an alert category otherwise. The agent must never see it.
_LABEL_COLUMN_DATASETS = {"bgl", "thunderbird"}


def strip_label_column(dataset: str, line: str) -> str:
    line = line.rstrip("\n")
    if dataset in _LABEL_COLUMN_DATASETS:
        _, _, rest = line.partition(" ")
        return rest
    return line


def raw_line_label(dataset: str, line: str) -> Label | None:
    """The line's own label (`-` = normal, any other tag = abnormal), or None when the dataset has no per-line labels."""
    if dataset not in _LABEL_COLUMN_DATASETS:
        return None
    return "normal" if line.partition(" ")[0] == "-" else "abnormal"


class DatasetReplaySource(LogSource):
    def __init__(
        self, path: Path, dataset: str, split: str | None = None, splits_dir: Path | None = None
    ) -> None:
        self.path, self.dataset, self.split, self.splits_dir = Path(path), dataset, split, splits_dir
        self._by_id: dict[str, Window] = {}

    def load_pool(self) -> list[Sample]:
        """Every record in the file as a Sample, ignoring the split."""
        return [self._to_sample(r) for r in json.loads(self.path.read_text())]

    def records(self) -> Iterator[Sample]:
        samples = self.load_pool()
        if self.split is not None:
            if self.splits_dir is None:
                raise ValueError("a split was requested but no splits_dir was given")
            assignments = load_manifest(self.splits_dir, self.dataset)
            samples = [s for s in samples if assignments.get(s.window.id) == self.split]
        for sample in samples:
            self._by_id[sample.window.id] = sample.window
            yield sample

    def windows(self) -> Iterator[Window]:
        for sample in self.records():
            yield sample.window

    def raw_lines(self, window_id: str, before: int = 0, after: int = 0) -> list[str]:
        # Dataset records are independent windows: there is no surrounding context to add.
        if not self._by_id:
            list(self.records())
        return list(self._by_id[window_id].raw_lines)

    def _to_sample(self, record: dict) -> Sample:
        meta = record["metadata"]
        raw = meta["raw_content"]
        window = Window(
            id=meta["identity"]["id"],
            dataset=self.dataset,
            raw_lines=[strip_label_column(self.dataset, l) for l in raw["raw_log_sequence"]],
            templates=record.get("input"),
            start_ts=raw.get("start_timestamp"),
            end_ts=raw.get("end_timestamp"),
        )
        return Sample(window=window, gold=normalize_label(record["classification"]))
