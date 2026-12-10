"""
Measures the size of the de-duplicated sampling pool of each dataset (K representatives per template
sequence and class; HDFS cross-class groups removed), before any ledger exclusion. Same pool builder as the
gold and production draws (dedup_pool.py).

Usage (from the repo root; streams about 9 GB in total, expect several minutes):
    uv run python -m src.help_functions.measure_pool_sizes
"""

import argparse
import json

from src.help_functions.dedup_pool import build_deduplicated_pool

# dataset -> (abnormal label string, drop cross-class groups)
DATASETS = {"bgl": ("abnormal", False), "hdfs": ("anomaly", True), "thunderbird": ("abnormal", False)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pool sizes after the K cap and the HDFS cross-class filter.")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output_path", default="docs/pool_size_measurement.json")
    args = parser.parse_args()

    result = {}
    for name, (abnormal_label, exclude_cross_class) in DATASETS.items():
        normal_ids, abnormal_ids = build_deduplicated_pool(
            f"dataset_short/{name}/full_not_explained.json",
            abnormal_label=abnormal_label,
            k=args.k,
            exclude_cross_class=exclude_cross_class,
        )
        result[name] = {"k": args.k, "pool_normal": len(normal_ids), "pool_abnormal": len(abnormal_ids)}
        print(name, result[name], flush=True)

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
