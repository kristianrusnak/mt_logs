"""Build the reference index: `python -m mt_agent.reference.build [--dataset bgl] [--fraction 0.7]`.

Streams the full labelled pool of a dataset (too big to load: 1 to 5 GB) and counts templates per label. A pool
window is skipped when
- its id is in `used_ids.json` or in the dev/holdout manifest (those are the eval data), or
- it falls in the reserved share: whether a window feeds the index is decided by a hash of its id, so the split is
  stable, independent of file order, and keeps both classes at the same ratio. Reserved windows are the room left to
  grow dev/holdout later; the index never sees them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

from mt_agent.config import REPO_ROOT, Config, load_config, resolve_path
from mt_agent.reference.index import COUNT_CAP, LABELS, ReferenceIndex
from mt_agent.schemas.models import normalize_label
from mt_agent.sources.dataset_replay import raw_line_label
from mt_agent.splits import load_manifest, manifest_path


def iter_records(path: Path) -> Iterator[dict]:
    """Yield the records of a `json.dump(..., indent=2)` array one at a time, without loading the file."""
    with path.open(encoding="utf-8") as f:
        if f.readline().strip() != "[":
            raise ValueError(f"{path} is not a JSON array")
        buf: list[str] | None = None
        for line in f:
            text = line.rstrip("\n")
            if buf is None:
                if text == "  {":
                    buf = [text]
                elif text.strip() not in ("", "]"):
                    raise ValueError(f"{path}: unexpected line outside a record: {text[:60]!r}")
            elif text in ("  }", "  },"):
                buf.append("  }")
                yield json.loads("\n".join(buf))
                buf = None
            else:
                buf.append(text)
        if buf is not None:
            raise ValueError(f"{path}: truncated record at the end of the file")


def in_reference(window_id: str, fraction: float, seed: int) -> bool:
    digest = hashlib.sha1(f"{seed}:{window_id}".encode()).hexdigest()
    return int(digest[:8], 16) / 16**8 < fraction


def excluded_ids(config: Config, dataset: str) -> set[str]:
    """Every id that belongs to the eval data or was already drawn for a gold / production set."""
    ids = {row["id"] for row in json.loads(resolve_path(config.reference.dataset(dataset).used_ids).read_text())}
    splits_dir = REPO_ROOT / config.eval.splits_dir
    if manifest_path(splits_dir, dataset).exists():
        ids |= set(load_manifest(splits_dir, dataset))
    return ids


def build_index(
    dataset: str, records: Iterable[dict], excluded: set[str], fraction: float, seed: int, progress_every: int = 0
) -> ReferenceIndex:
    windows = Counter()
    lines = Counter()
    skipped = {"used": Counter(), "reserved": Counter()}
    line_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    window_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    hist: dict[str, list[Counter]] = defaultdict(lambda: [Counter(), Counter()])
    own_line_labels = False
    seen = 0

    for record in records:
        seen += 1
        if progress_every and seen % progress_every == 0:
            print(f"  {dataset}: {seen} pool windows read", file=sys.stderr, flush=True)
        meta = record["metadata"]
        window_id = meta["identity"]["id"]
        label = normalize_label(record["classification"])
        if window_id in excluded:
            skipped["used"][label] += 1
            continue
        if not in_reference(window_id, fraction, seed):
            skipped["reserved"][label] += 1
            continue
        templates = record["input"]
        raw = meta["raw_content"]["raw_log_sequence"]
        if len(templates) != len(raw):
            raise ValueError(f"{dataset} window {window_id}: {len(templates)} templates for {len(raw)} lines")

        windows[label] += 1
        per_window = Counter(templates)
        for template, line in zip(templates, raw):
            own = raw_line_label(dataset, line)
            own_line_labels = own_line_labels or own is not None
            line_label = own or label
            lines[line_label] += 1
            line_counts[template][LABELS.index(line_label)] += 1
        for template, n in per_window.items():
            window_counts[template][LABELS.index(label)] += 1
            hist[template][LABELS.index(label)][min(n, COUNT_CAP)] += 1

    index = ReferenceIndex(
        {
            "dataset": dataset,
            "line_basis": "the line's own tag" if own_line_labels else "the window's label (no per-line labels)",
            "windows": {k: windows[k] for k in LABELS},
            "lines": {k: lines[k] for k in LABELS},
            "pool": {
                "windows_read": seen,
                "fraction": fraction,
                "seed": seed,
                "used_or_eval": {k: skipped["used"][k] for k in LABELS},
                "reserved": {k: skipped["reserved"][k] for k in LABELS},
            },
            "templates": {
                t: {
                    "lines": line_counts[t],
                    "windows": window_counts[t],
                    "hist": [{str(c): n for c, n in sorted(h.items())} for h in hist[t]],
                }
                for t in line_counts
            },
        }
    )
    return index


def run(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mt_agent.reference.build")
    parser.add_argument("--dataset", action="append", help="default: every configured dataset")
    parser.add_argument("--fraction", type=float, default=None, help="override reference.fraction")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config) if args.config else load_config()
    cfg = config.reference
    fraction = args.fraction if args.fraction is not None else cfg.fraction
    for dataset in args.dataset or sorted(cfg.datasets):
        pool_path = resolve_path(cfg.dataset(dataset).pool)
        index = build_index(
            dataset, iter_records(pool_path), excluded_ids(config, dataset), fraction, cfg.seed, progress_every=50_000
        )
        path = cfg.index_path(dataset)
        index.save(path)
        pool = index.data["pool"]
        print(f"{dataset}: wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(index.templates)} templates)")
        print(f"  line counts by {index.line_basis}; pool windows read: {pool['windows_read']}")
        for name, counts in (
            ("reference", index.windows),
            ("reserved", pool["reserved"]),
            ("used/eval", pool["used_or_eval"]),
        ):
            print(f"  {name:10s} normal={counts['normal']:7d}  abnormal={counts['abnormal']:7d}")


if __name__ == "__main__":
    run()
