"""
Measures how many log lines each unit of a full dataset file holds (lines per HDFS block; 20 for the
fixed-window datasets) and writes the summary per class to a JSON file.

Usage (from the repo root; streams the multi-GB file once, expect several minutes):
    uv run python -m src.help_functions.measure_block_lengths --dataset hdfs
"""

import argparse
import collections
import json

import json_stream


def _summary(counts: collections.Counter) -> dict:
    values = sorted(counts.elements())
    n = len(values)
    return {
        "n": n,
        "min": values[0],
        "median": values[n // 2],
        "mean": round(sum(values) / n, 2),
        "p95": values[int(n * 0.95)],
        "p99": values[int(n * 0.99)],
        "max": values[-1],
        "total_lines": sum(values),
        "over_100_lines": sum(v > 100 for v in values),
    }


def measure(dataset_path: str) -> dict:
    overall: collections.Counter = collections.Counter()
    per_class: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with open(dataset_path, "r", encoding="utf-8") as f:
        for item in json_stream.load(f):
            # json_stream is forward-only: read `input` before `classification`
            length = sum(1 for _ in item["input"])
            classification = item["classification"]
            overall[length] += 1
            per_class[classification][length] += 1
    return {name: _summary(c) for name, c in [("all", overall), *per_class.items()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lines-per-unit statistics of a full dataset file.")
    parser.add_argument("--dataset", default="hdfs", choices=["bgl", "hdfs", "thunderbird"])
    parser.add_argument("--source_path", default=None, help="Defaults to dataset_short/<dataset>/full_not_explained.json")
    parser.add_argument("--output_path", default="docs/block_length_measurement.json")
    args = parser.parse_args()

    source = args.source_path or f"dataset_short/{args.dataset}/full_not_explained.json"
    result = {args.dataset: measure(source)}
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
