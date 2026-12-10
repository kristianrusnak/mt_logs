"""
Measures the line-level properties of the three full datasets (templates, alert tags, line
lengths, time span, lines per HDFS block) for the table and figures of thesis section 3.1.

Usage (from the repo root; streams each multi-GB file once):
    uv run python -m src.help_functions.measure_line_properties
"""

import argparse
import datetime
import json
import os
from collections import Counter

DATASETS = ["hdfs", "bgl", "thunderbird"]


def iter_records(path: str, chunk_size: int = 1 << 22):
    """Yields the objects of a top-level JSON array one by one without loading the file."""
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        buffer = f.read(chunk_size).lstrip()
        if not buffer.startswith("["):
            raise ValueError(f"{path} is not a JSON array")
        pos = 1
        while True:
            while pos < len(buffer) and buffer[pos] in " \t\r\n,":
                pos += 1
            if pos < len(buffer) and buffer[pos] == "]":
                return
            try:
                record, pos = decoder.raw_decode(buffer, pos)
            except json.JSONDecodeError:
                more = f.read(chunk_size)
                if not more:
                    raise
                buffer = buffer[pos:] + more
                pos = 0
                continue
            yield record


def _median(histogram: Counter) -> int:
    half = sum(histogram.values()) // 2
    seen = 0
    for value in sorted(histogram):
        seen += histogram[value]
        if seen > half:
            return value
    raise ValueError("empty histogram")


def measure(dataset: str, path: str) -> dict:
    templates: Counter = Counter()
    tags: Counter = Counter()
    raw_lengths: Counter = Counter()
    unit_lengths: dict[str, Counter] = {}
    lines_per_class: Counter = Counter()
    first = last = None

    for record in iter_records(path):
        template_list = record["input"]
        raw_lines = record["metadata"]["raw_content"]["raw_log_sequence"]
        if len(template_list) != len(raw_lines):
            raise ValueError("template and raw line count differ")
        label = record["classification"]

        templates.update(template_list)
        lines_per_class[label] += len(raw_lines)
        unit_lengths.setdefault(label, Counter())[len(raw_lines)] += 1

        for line in raw_lines:
            if dataset == "hdfs":
                # "081109 203615 148 INFO ..." -> date and time, no label column
                stamp = line[:13]
                raw_lengths[len(line)] += 1
            else:
                # "<tag> <epoch> ..." -> the tag is the label and is not counted as line text
                tag, epoch, _ = line.split(" ", 2)
                stamp = int(epoch)
                raw_lengths[len(line) - len(tag) - 1] += 1
                if tag != "-":
                    tags[tag] += 1
            if first is None or stamp < first:
                first = stamp
            if last is None or stamp > last:
                last = stamp

    if dataset == "hdfs":
        start = datetime.datetime.strptime(first, "%y%m%d %H%M%S")
        end = datetime.datetime.strptime(last, "%y%m%d %H%M%S")
    else:
        start = datetime.datetime.fromtimestamp(first, datetime.UTC).replace(tzinfo=None)
        end = datetime.datetime.fromtimestamp(last, datetime.UTC).replace(tzinfo=None)

    total_lines = sum(templates.values())
    ranked = [count for _, count in templates.most_common()]
    covering = {}
    for share in (0.5, 0.9, 0.99):
        running = 0
        for rank, count in enumerate(ranked, start=1):
            running += count
            if running >= share * total_lines:
                covering[str(share)] = rank
                break

    result = {
        "total_lines": total_lines,
        "lines_per_class": dict(lines_per_class),
        "distinct_templates": len(templates),
        "top10_share": sum(ranked[:10]) / total_lines,
        "templates_covering": covering,
        "template_counts_ranked": ranked,
        "median_raw_line_chars": _median(raw_lengths),
        "first_timestamp": start.isoformat(sep=" "),
        "last_timestamp": end.isoformat(sep=" "),
        "span_days": round((end - start).total_seconds() / 86400, 2),
    }
    if dataset == "hdfs":
        result["block_length_histogram"] = {
            label: dict(sorted(hist.items())) for label, hist in unit_lengths.items()
        }
    else:
        result["tagged_lines"] = sum(tags.values())
        result["alert_tags"] = dict(tags.most_common())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Line-level properties of the full datasets.")
    parser.add_argument("--data_dir", default="dataset_short",
                        help="directory with <dataset>/full_not_explained.json")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--output", default="docs/line_properties_measurement.json")
    args = parser.parse_args()

    results = {}
    for name in args.datasets:
        path = os.path.join(args.data_dir, name, "full_not_explained.json")
        print(f"Measuring {name} from {path} ...", flush=True)
        results[name] = measure(name, path)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
        summary = {k: v for k, v in results[name].items()
                   if k not in ("template_counts_ranked", "block_length_histogram")}
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
