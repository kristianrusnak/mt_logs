"""Check a stored summary tree against the dataset labels (no model calls).

    python -m eval.tree_check                       # the newest tree in the store
    python -m eval.tree_check --root <node id> --out eval_runs/tree/report.json

Walks the tree from its top node and reports:
- leaf accuracy against the gold labels, and abnormal recall / precision;
- the top node's abnormal count against the gold count;
- structural problems: parents whose classification contradicts their counts, counts that are not the sum of the children;
- parents that claim faults in "all N sequences" although some of the N are normal (the overclaim `summary-v1.0` made at every level);
- parent explanations that look like stubs (cut off or a few words), and the mean explanation length per level.
It prints one summary line and writes the full report (including the top explanation) to `--out`, so the numbers can be
committed without the store, which is git-ignored.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from eval.accuracy import is_stub
from mt_agent.config import Config, load_config
from mt_agent.schemas.models import TreeNode
from mt_agent.sources.dataset_replay import DatasetReplaySource
from mt_agent.store import Store, open_store
from mt_agent.tree.builder import rule_contradiction


# "across all 1000 BGL log sequences", "spanning all 300 sequences": the number is the node's whole window count
_ALL_N_SEQUENCES = re.compile(r"\ball\s+(\d[\d,]*)\s+(?:[A-Za-z]+\s+){0,2}sequences\b", re.IGNORECASE)


def overclaims(node: TreeNode) -> bool:
    """A mixed parent (some windows normal, some abnormal) whose explanation says "all N sequences" with N = its window count."""
    total = node.normal_count + node.abnormal_count
    if not (0 < node.abnormal_count < total):
        return False
    return any(int(m.group(1).replace(",", "")) == total for m in _ALL_N_SEQUENCES.finditer(node.verdict.explanation))


def walk(store: Store, root: TreeNode) -> list[TreeNode]:
    """Every node under `root` once (a lone node carried up appears only once), parents before children."""
    seen: dict[str, TreeNode] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if node.id in seen:
            continue
        seen[node.id] = node
        stack.extend(reversed(store.children(node.id)))
    return list(seen.values())


def check(store: Store, root: TreeNode, gold: dict[str, str]) -> dict:
    nodes = walk(store, root)
    leaves = [n for n in nodes if n.level == 0]
    parents = [n for n in nodes if n.level > 0]
    confusion: Counter = Counter()
    for leaf in leaves:
        confusion[(gold.get(leaf.window_id, "unknown"), leaf.verdict.classification)] += 1
    tp, fp = confusion[("abnormal", "abnormal")], confusion[("normal", "abnormal")]
    fn, tn = confusion[("abnormal", "normal")], confusion[("normal", "normal")]
    known = tp + fp + fn + tn
    gold_abnormal = sum(1 for leaf in leaves if gold.get(leaf.window_id) == "abnormal")

    contradictions = [msg for msg in map(rule_contradiction, parents) if msg]
    child_sums = []
    for parent in parents:
        kids = store.children(parent.id)
        if (parent.normal_count, parent.abnormal_count) != (sum(k.normal_count for k in kids), sum(k.abnormal_count for k in kids)):
            child_sums.append(parent.id)
    length: dict[int, list[int]] = {}
    for node in parents:
        length.setdefault(node.level, []).append(len(node.verdict.explanation))

    return {
        "root_id": root.id,
        "agent": leaves[0].producer if leaves else None,
        "summarizer": parents[0].producer if parents else None,
        "windows": len(leaves),
        "levels": root.level,
        "parents": len(parents),
        "leaf": {
            "accuracy": round((tp + tn) / known, 4) if known else None,
            "abnormal_recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "abnormal_precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "unknown_gold": len(leaves) - known,
        },
        "top": {
            "classification": root.verdict.classification,
            "abnormal_count": root.abnormal_count,
            "predicted_abnormal_leaves": sum(1 for leaf in leaves if leaf.verdict.classification == "abnormal"),
            "gold_abnormal": gold_abnormal,
            "explanation_chars": len(root.verdict.explanation),
        },
        "rule_contradictions": contradictions,
        "count_mismatches": child_sums,
        "overclaiming_parents": [n.id for n in parents if overclaims(n)],
        "stub_parents": [n.id for n in parents if is_stub(n.verdict.explanation)],
        "mean_explanation_chars_by_level": {str(k): round(sum(v) / len(v)) for k, v in sorted(length.items())},
        "top_explanation": root.verdict.explanation,
    }


def summary_line(report: dict, dataset: str, scope: str, fan_in: int) -> str:
    leaf, top = report["leaf"], report["top"]
    problems = (len(report["rule_contradictions"]) + len(report["count_mismatches"]) + len(report["stub_parents"])
                + len(report["overclaiming_parents"]))
    return (f"check {dataset} {scope} fan_in={fan_in}: {report['windows']} windows, {report['levels']} levels, leaf accuracy {leaf['accuracy']}, "
            f"abnormal {top['abnormal_count']} in the tree vs {top['gold_abnormal']} gold, top {top['classification'].upper()}, "
            f"{problems} problems ({len(report['rule_contradictions'])} contradictions, {len(report['count_mismatches'])} count mismatches, "
            f"{len(report['stub_parents'])} stubs, {len(report['overclaiming_parents'])} overclaims)")


def run(argv: list[str] | None = None, config: Config | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--store", default=None, help="store URL (default: store.url)")
    parser.add_argument("--root", default=None, help="top node id (default: the newest tree)")
    parser.add_argument("--out", default=None, help="write the full report here as JSON")
    args = parser.parse_args(argv)
    config = config or (load_config(args.config) if args.config else load_config())
    store = open_store(args.store or config.store.url)
    try:
        trees = store.list_trees()
        record = next((t for t in trees if t.root_id == args.root), None) if args.root else (trees[0] if trees else None)
        if record is None:
            raise SystemExit("no such tree in the store" if args.root else "no stored trees yet")
        root = store.get_node(record.root_id)
        pool = DatasetReplaySource(config.eval.dataset_path(record.dataset), record.dataset).load_pool()
        report = check(store, root, {s.window.id: s.gold for s in pool})
        report |= {"dataset": record.dataset, "scope": record.scope, "fan_in": record.fan_in, "created_at": record.created_at}
    finally:
        store.close()
    print(summary_line(report, record.dataset, record.scope, record.fan_in))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    run()
