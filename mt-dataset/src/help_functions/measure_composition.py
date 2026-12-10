"""
Compares the composition of the production set with the full population of each dataset
(figure and first paragraph of thesis section 3.6).

Duplicates are defined as in measure_population.py: records with the same ordered `input`
list (the parsed log templates).

Usage (from the repo root):
    uv run python -m src.help_functions.measure_composition
"""

import argparse
import hashlib
import json
import os
from collections import Counter

import json_stream

DATASETS = ["bgl", "hdfs", "thunderbird"]


def composition(records) -> dict:
    """records yields (template list, classification) pairs."""
    clusters: Counter = Counter()
    templates: set[str] = set()
    abnormal = 0
    for lines, classification in records:
        clusters[hashlib.md5("\n".join(lines).encode("utf-8")).hexdigest()] += 1
        templates.update(lines)
        abnormal += classification != "normal"
    return {
        "total": sum(clusters.values()),
        "abnormal": abnormal,
        "unique_sequences": len(clusters),
        "largest_cluster_records": max(clusters.values()),
        "distinct_templates": len(templates),
    }


def full_records(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for item in json_stream.load(f):
            # forward-only stream: `input` has to be read before `classification`
            lines = list(item["input"])
            yield lines, item["classification"]


def production_records(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for item in json.load(f):
            yield item["input"], item["classification"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Composition of the production set and the full datasets.")
    parser.add_argument("--data_dir", default="dataset_short")
    parser.add_argument("--output", default="docs/composition_measurement.json")
    args = parser.parse_args()

    results = {}
    for name in DATASETS:
        directory = os.path.join(args.data_dir, name)
        print(f"Measuring {name} ...", flush=True)
        results[name] = {
            "full": composition(full_records(os.path.join(directory, "full_not_explained.json"))),
            "production": composition(production_records(os.path.join(directory, "production_judged.json"))),
        }
        print(json.dumps(results[name]))

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
