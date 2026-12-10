"""Per-template counts from a reference pool, and the per-window profile the `template_stats` tool returns.

The pool is never the dev/holdout data (see `build.py`). Counts are kept per label so the agent can compare
"how common is this template in normal logs" with "how common in abnormal logs" without the pool's class mix
getting in the way: the rates are shares of each class, not a posterior.

What "label" means depends on the dataset:
- BGL / Thunderbird: every raw line carries its own tag (`-` = normal), so line counts use the line's own label.
- HDFS: only the block (the window) is labelled, so line counts use the block's label. For abnormal blocks that
  means "occurs in an abnormal block", not "is the faulty line"; the normal side is exact (a normal block has no faulty line).
Window counts always use the window's label.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from mt_agent.schemas.models import Window

LABELS = ("normal", "abnormal")
COUNT_CAP = 20  # per-window occurrence counts are bucketed at this value ("20 or more")


def _sig(x: float) -> float:
    return float(f"{x:.3g}")


def _ranges(numbers: list[int]) -> str:
    """[1,2,3,7] -> "1-3,7"."""
    out: list[str] = []
    start = prev = numbers[0]
    for n in [*numbers[1:], None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        if n is not None:
            start = prev = n
    return ",".join(out)


class ReferenceIndex:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.dataset: str = data["dataset"]
        self.windows: dict[str, int] = data["windows"]
        self.lines: dict[str, int] = data["lines"]
        self.templates: dict[str, dict] = data["templates"]

    @property
    def line_basis(self) -> str:
        return self.data["line_basis"]

    @classmethod
    def load(cls, path: Path) -> ReferenceIndex:
        if not path.exists():
            raise FileNotFoundError(f"no reference index at {path}; run `python -m mt_agent.reference.build`")
        return cls(json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, separators=(",", ":"), sort_keys=True) + "\n")

    def stats(self, template: str, count_in_window: int) -> dict[str, dict] | None:
        """Per-label stats for one template, or None when the pool never saw it."""
        entry = self.templates.get(template)
        if entry is None:
            return None
        capped = min(count_in_window, COUNT_CAP)
        out: dict[str, dict] = {}
        for i, label in enumerate(LABELS):
            n_lines, n_windows = entry["lines"][i], entry["windows"][i]
            hist = entry["hist"][i]
            at_least = sum(n for c, n in hist.items() if int(c) >= capped)
            out[label] = {
                "lines": n_lines,
                "line_rate": _sig(n_lines / self.lines[label]) if self.lines[label] else None,
                "windows": n_windows,
                "window_rate": _sig(n_windows / self.windows[label]) if self.windows[label] else None,
                # of this label's windows that contain the template: share with at least this many occurrences
                "windows_with_count_ge": _sig(at_least / n_windows) if n_windows else None,
            }
        return out


def profile_window(index: ReferenceIndex, window: Window, lines: list[int] | None = None) -> dict:
    """One entry per distinct template of `window` (or only those on the 1-based `lines`), with reference stats."""
    if window.templates is None:
        raise ValueError(f"window {window.id} has no templates")
    if len(window.templates) != len(window.raw_lines):
        raise ValueError(f"window {window.id}: {len(window.templates)} templates for {len(window.raw_lines)} lines")
    wanted = None
    if lines is not None:
        bad = [n for n in lines if not 1 <= n <= len(window.templates)]
        if bad:
            raise ValueError(f"line numbers out of range 1..{len(window.templates)}: {bad}")
        wanted = set(lines)

    by_template: dict[str, list[int]] = defaultdict(list)
    for number, template in enumerate(window.templates, start=1):
        by_template[template].append(number)

    entries = []
    for template, numbers in by_template.items():
        if wanted is not None and wanted.isdisjoint(numbers):
            continue
        stats = index.stats(template, len(numbers))
        entries.append(
            {
                "lines": _ranges(numbers),
                "count": len(numbers),
                "template": template,
                "seen_in_reference": stats is not None,
                **(stats or {}),
            }
        )
    return {
        "reference": {"windows": index.windows, "lines": index.lines, "line_counts_by": index.line_basis},
        "templates": entries,
    }
