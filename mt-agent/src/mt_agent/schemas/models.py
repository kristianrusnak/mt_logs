"""Core data shapes shared by every module."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["normal", "abnormal"]

# mt-dataset labels HDFS anomalies as "anomaly"; everything here uses "abnormal".
_LABEL_ALIASES = {"normal": "normal", "abnormal": "abnormal", "anomaly": "abnormal"}


def normalize_label(raw: str) -> Label:
    try:
        return _LABEL_ALIASES[raw.strip().lower()]  # type: ignore[return-value]
    except KeyError:
        raise ValueError(f"unknown label: {raw!r}") from None


class NoveltyReport(BaseModel):
    """What the watcher (EW) found in a window. Empty until EW is designed."""

    novel_templates: list[str] = Field(default_factory=list)

    @property
    def novel_count(self) -> int:
        return len(self.novel_templates)


class Window(BaseModel):
    """One evaluation unit: 20 lines (BGL, Thunderbird) or one whole block (HDFS)."""

    id: str
    dataset: str
    raw_lines: list[str]
    templates: list[str] | None = None
    start_ts: str | None = None
    end_ts: str | None = None
    novelty: NoveltyReport | None = None
    detector_hint: float | None = None  # optional score from the external detector


class Verdict(BaseModel):
    """Agent output, same contract as the mt-dataset records."""

    classification: Label
    explanation: str  # root cause, sequence summary, contrast with the opposite verdict


class ReasonedVerdict(BaseModel):
    """`Verdict` with the explanation generated before the label (field order is the generation order).

    Only the structured-output schema differs; the agent still returns a `Verdict`.
    """

    explanation: str
    classification: Label


class Sample(BaseModel):
    """A window plus its dataset label. Only eval sees `gold`; the agent gets the window alone."""

    window: Window
    gold: Label


class TreeNode(BaseModel):
    """Leaf = one window's verdict. Parent = summary of up to `fan_in` children (verdicts only).

    `id` is derived from what produced the node (see `mt_agent.tree.builder`), so the same window or the same children with
    the same agent / summarizer give the same id and are found again in the store instead of being recomputed.
    """

    id: str
    level: int  # 0 = leaf; a parent is one above its highest child
    verdict: Verdict
    dataset: str = ""
    producer: str = ""  # "<prompt version>@<model>" of the agent (leaf) or summarizer (parent) that made the verdict
    window_id: str | None = None  # leaves only
    child_ids: list[str] = Field(default_factory=list)
    start_ts: str | None = None
    end_ts: str | None = None
    normal_count: int = 0
    abnormal_count: int = 0
    novel_count: int | None = None  # filled once EW exists


class TreeRecord(BaseModel):
    """One built tree, as listed by `Store.list_trees`: its top node and the scope it was built for."""

    root_id: str
    dataset: str
    scope: str  # e.g. "last=100"
    fan_in: int
    n_windows: int
    created_at: str  # UTC, ISO 8601
