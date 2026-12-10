"""Re-read finished run files and report the metrics, including the explanation checks. No model calls.

    python -m eval.rescore eval_runs/runs/20261115-211931_hdfs_dev_classify-v0.1_mimo-2.6-flash.jsonl ...

Run files written before the explanation checks existed are scored the same way, so old and new runs compare.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from eval.accuracy import compute_metrics, print_metrics


def run(argv: list[str] | None = None) -> list[dict]:
    paths = [Path(p) for p in (sys.argv[1:] if argv is None else argv)]
    if not paths:
        raise SystemExit("usage: python -m eval.rescore RUN.jsonl [RUN.jsonl ...]")
    results = []
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        metrics = compute_metrics(rows)
        metrics["cached"] = sum(1 for r in rows if r.get("cached"))
        print(f"== {path.name} (n={metrics['n']})")
        print_metrics(metrics)
        results.append(metrics)
    return results


if __name__ == "__main__":
    run()
