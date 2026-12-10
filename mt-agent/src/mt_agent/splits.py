"""Frozen dev/holdout split, one manifest per dataset.

`dev` is what the prompt and agent are developed on; `holdout` is checked once at the end.
The split is stratified per class (normal / abnormal are split separately), so both sets keep
whatever class ratio the pool has. Rerunning after the pool grows keeps every existing
assignment and places only the new records, so the dev/holdout ratio holds per class.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Literal

from mt_agent.schemas.models import Label

SplitName = Literal["dev", "holdout"]


def manifest_path(splits_dir: Path, dataset: str) -> Path:
    return splits_dir / f"{dataset}.json"


def load_manifest(splits_dir: Path, dataset: str) -> dict[str, SplitName]:
    path = manifest_path(splits_dir, dataset)
    if not path.exists():
        raise FileNotFoundError(f"no split manifest at {path}; run `python -m eval.make_splits`")
    return json.loads(path.read_text())["assignments"]


def build_assignments(
    pool: list[tuple[str, Label]],
    existing: dict[str, SplitName],
    holdout_fraction: float,
    seed: int,
) -> dict[str, SplitName]:
    """Keep `existing`; assign ids not in it so each class ends up at `holdout_fraction` holdout."""
    ids = [i for i, _ in pool]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate window ids in the pool")
    by_class: dict[Label, list[str]] = defaultdict(list)
    for window_id, label in pool:
        by_class[label].append(window_id)

    assignments = {i: s for i, s in existing.items() if i in set(ids)}
    for label, class_ids in sorted(by_class.items()):
        new = sorted(i for i in class_ids if i not in assignments)
        random.Random(f"{seed}:{label}").shuffle(new)
        target = round(holdout_fraction * len(class_ids))
        have = sum(1 for i in class_ids if assignments.get(i) == "holdout")
        n_holdout = max(0, min(len(new), target - have))
        for k, window_id in enumerate(new):
            assignments[window_id] = "holdout" if k < n_holdout else "dev"
    return assignments


def write_manifest(
    splits_dir: Path, dataset: str, assignments: dict[str, SplitName], holdout_fraction: float, seed: int
) -> Path:
    splits_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_path(splits_dir, dataset)
    payload = {
        "dataset": dataset,
        "holdout_fraction": holdout_fraction,
        "seed": seed,
        "assignments": dict(sorted(assignments.items())),
    }
    path.write_text(json.dumps(payload, indent=1) + "\n")
    return path
