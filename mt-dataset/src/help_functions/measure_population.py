import argparse
import hashlib
import json
import os
from collections import defaultdict

import json_stream

# (dataset name, label of the abnormal class in its full_not_explained.json)
DATASETS = [
    ("bgl", "abnormal"),
    ("hdfs", "anomaly"),
    ("thunderbird", "abnormal"),
]


def measure_population(dataset_path: str, abnormal_label: str) -> dict:
    """
    Streams dataset_path once and measures the class balance and the duplication of the
    full population of one dataset.

    A duplicate is a record whose ordered `input` list (the parsed log templates) is
    identical to another record's. The hash is the same one `dedup_pool.py` uses, so
    these numbers describe exactly the groups that the sampling cap works on. The same
    count is also taken over the raw lines (`unique_raw_sequences_overall`) to show why
    raw text is not used as the duplicate signal: every raw line carries a timestamp.

    Returns a plain dict that can be dumped to JSON.
    """
    # template hash -> [normal count, abnormal count]
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    raw_hashes: set[str] = set()
    total = normal = abnormal = other = 0

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json_stream.load(f)
        for item in data:
            # `input` has to be read before `classification`: json_stream items are
            # forward-only streams that follow the key order of the file.
            template_hash = hashlib.md5("\n".join(item["input"]).encode("utf-8")).hexdigest()
            classification = item["classification"]
            # `metadata` comes after `input` and `classification` in the file, so the raw
            # lines can still be read here (forward-only stream, see above).
            raw_hash = hashlib.md5(
                "\n".join(item["metadata"]["raw_content"]["raw_log_sequence"]).encode("utf-8")
            ).hexdigest()
            raw_hashes.add(raw_hash)

            total += 1
            if classification == "normal":
                normal += 1
                counts[template_hash][0] += 1
            elif classification == abnormal_label:
                abnormal += 1
                counts[template_hash][1] += 1
            else:
                other += 1

    unique_normal = sum(1 for n, _ in counts.values() if n > 0)
    unique_abnormal = sum(1 for _, a in counts.values() if a > 0)
    cross_class = [(n, a) for n, a in counts.values() if n > 0 and a > 0]
    largest = max(counts.values(), key=lambda c: c[0] + c[1])

    return {
        "total": total,
        "normal": normal,
        "abnormal": abnormal,
        "other_label": other,
        "imbalance_ratio": round(normal / abnormal, 1) if abnormal else None,
        "unique_raw_sequences_overall": len(raw_hashes),
        "unique_sequences_overall": len(counts),
        "unique_sequences_normal": unique_normal,
        "unique_sequences_abnormal": unique_abnormal,
        "largest_cluster_records": sum(largest),
        "largest_cluster_normal": largest[0],
        "largest_cluster_abnormal": largest[1],
        "cross_class_groups": len(cross_class),
        "cross_class_records": sum(n + a for n, a in cross_class),
        "cross_class_records_normal": sum(n for n, _ in cross_class),
        "cross_class_records_abnormal": sum(a for _, a in cross_class),
    }


def format_table(results: dict[str, dict]) -> str:
    def pct(part: int, whole: int) -> str:
        return f"{100 * part / whole:.1f}%" if whole else "n/a"

    lines = [
        "| Dataset | Total | Normal / Abnormal | Ratio | Unique raw seq. | Unique seq. overall | "
        "Unique seq. normal | Unique seq. abnormal | Largest cluster | Cross-class groups |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['total']:,} | {r['normal']:,} / {r['abnormal']:,} | "
            f"{r['imbalance_ratio']}:1 | "
            f"{r['unique_raw_sequences_overall']:,} ({pct(r['unique_raw_sequences_overall'], r['total'])}) | "
            f"{r['unique_sequences_overall']:,} ({pct(r['unique_sequences_overall'], r['total'])}) | "
            f"{r['unique_sequences_normal']:,} ({pct(r['unique_sequences_normal'], r['normal'])}) | "
            f"{r['unique_sequences_abnormal']:,} ({pct(r['unique_sequences_abnormal'], r['abnormal'])}) | "
            f"{r['largest_cluster_records']:,} ({pct(r['largest_cluster_records'], r['total'])}) | "
            f"{r['cross_class_groups']:,} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure class balance and template-sequence duplication of the full "
        "BGL, HDFS and Thunderbird datasets (the table of thesis section 3.2)."
    )
    parser.add_argument("--data_dir", default="dataset_short",
                        help="directory with <dataset>/full_not_explained.json")
    parser.add_argument("--datasets", nargs="+", default=[d for d, _ in DATASETS],
                        choices=[d for d, _ in DATASETS])
    parser.add_argument("--output", default="docs/population_measurement.json",
                        help="where the measured values are written as JSON")
    args = parser.parse_args()

    abnormal_labels = dict(DATASETS)
    results: dict[str, dict] = {}
    for name in args.datasets:
        path = os.path.join(args.data_dir, name, "full_not_explained.json")
        print(f"Measuring {name} from {path} ...", flush=True)
        results[name] = measure_population(path, abnormal_labels[name])

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    print(format_table(results))
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
