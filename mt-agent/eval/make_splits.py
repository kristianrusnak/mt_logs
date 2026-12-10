"""Create or extend the frozen dev/holdout manifests: `python -m eval.make_splits [--dataset bgl]`.

Existing assignments are kept; only records not yet in a manifest are placed (per class).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from mt_agent.config import REPO_ROOT, load_config
from mt_agent.sources.dataset_replay import DatasetReplaySource
from mt_agent.splits import build_assignments, load_manifest, manifest_path, write_manifest


def run(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="eval.make_splits")
    parser.add_argument("--dataset", action="append", help="default: every configured dataset")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config) if args.config else load_config()
    cfg = config.eval
    splits_dir = REPO_ROOT / cfg.splits_dir
    for dataset in args.dataset or sorted(cfg.datasets):
        pool = DatasetReplaySource(cfg.dataset_path(dataset), dataset).load_pool()
        existing = load_manifest(splits_dir, dataset) if manifest_path(splits_dir, dataset).exists() else {}
        assignments = build_assignments(
            [(s.window.id, s.gold) for s in pool], existing, cfg.holdout_fraction, cfg.split_seed
        )
        path = write_manifest(splits_dir, dataset, assignments, cfg.holdout_fraction, cfg.split_seed)
        counts = Counter((assignments[s.window.id], s.gold) for s in pool)
        print(f"{dataset}: wrote {path} ({len(existing)} kept, {len(assignments) - len(existing)} new)")
        for split in ("dev", "holdout"):
            print(f"  {split:8s} normal={counts[(split, 'normal')]:5d}  abnormal={counts[(split, 'abnormal')]:5d}")


if __name__ == "__main__":
    run()
