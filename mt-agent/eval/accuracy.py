"""Classification accuracy of the agent vs the dataset labels, per dataset.

    python -m eval.accuracy --dataset bgl --split dev --n 100

Reads the pool from config and the frozen dev/holdout manifest (`python -m eval.make_splits`).
Reports accuracy, abnormal recall, abnormal precision, the confusion matrix and parse failures
(a window with no valid verdict counts as wrong). `holdout` is the final check and needs `--final`.

Results are cached per window id under a key made of the model, its settings and the prompt, so
rerunning (or resuming an interrupted run) never pays twice for the same window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from mt_agent.agent.graph import VerdictParseError, clean_explanation
from mt_agent.agent.prompts import get_prompt, resolve_version
from mt_agent.agent.versions import graph_of
from mt_agent.config import REPO_ROOT, Config, load_config
from mt_agent.schemas.models import Sample, Verdict
from mt_agent.sources.dataset_replay import DatasetReplaySource

LABELS = ("normal", "abnormal")
MIN_EXPLANATION_CHARS = 60  # a real 3-sentence explanation is several hundred characters
_STATED_VERDICT = re.compile(r"^\s*this log sequence is (normal|abnormal)\b", re.IGNORECASE)
# Words that point at what the explanation's reader never sees: the dataset notes in the prompt, the `template_stats` lookup and
# its reference collection. The judge only has the numbered log lines, so a claim resting on these is "not traceable to a line".
_UNSEEN_CITATION = re.compile(
    r"\breference\b|\bstatistics?\b|template_stats|\blookup\b|\bdataset\b|\bnotes?\b|\b\d+(\.\d+)?\s?%"
    r"|\b(normal|abnormal)[- ](side|windows?|logs?|collection)\b|\bzero (abnormal|normal)\b",
    re.IGNORECASE,
)


def stated_verdict(explanation: str | None) -> str | None:
    """The verdict the explanation opens with ("This log sequence is abnormal because ..."), if it has one."""
    m = _STATED_VERDICT.match(explanation or "")
    return m.group(1).lower() if m else None


def cites_unseen(explanation: str | None) -> bool:
    """The explanation leans on the dataset notes or the reference lookup, which the judge does not see (keyword check)."""
    return bool(explanation) and _UNSEEN_CITATION.search(explanation) is not None


def is_stub(explanation: str | None) -> bool:
    """A verdict with no usable explanation: a placeholder, a few words, or cut off mid-sentence.

    Such rows parse fine, so they never show up as parse failures. `None` (a parse failure) is not a stub.
    """
    if explanation is None:
        return False
    text = clean_explanation(explanation).strip()  # runs recorded before the cleanup still carry the echo
    return len(text) < MIN_EXPLANATION_CHARS or text[-1] not in ".!?\"')"


def sample_windows(
    samples: list[Sample], n: int | None, abnormal_ratio: float | None, seed: int
) -> list[Sample]:
    """Deterministic class-proportional sample of `n` (all if None); optionally force the abnormal share.

    Samples are ordered by a seeded shuffle per class and the first k taken, so a bigger `n`
    extends a smaller one (cached windows are reused).
    """
    by_class = {label: sorted((s for s in samples if s.gold == label), key=lambda s: s.window.id) for label in LABELS}
    for label, items in by_class.items():
        random.Random(f"{seed}:{label}").shuffle(items)
    normal, abnormal = by_class["normal"], by_class["abnormal"]

    if abnormal_ratio is not None:
        if not 0 < abnormal_ratio < 1:
            raise ValueError("--abnormal-ratio must be between 0 and 1")
        if n is None:  # keep every normal window, subsample abnormal to hit the ratio
            n_normal = len(normal)
            n_abnormal = round(n_normal * abnormal_ratio / (1 - abnormal_ratio))
        else:
            n_abnormal = round(n * abnormal_ratio)
            n_normal = n - n_abnormal
    elif n is None or n >= len(samples):
        return normal + abnormal
    else:
        n_abnormal = round(n * len(abnormal) / len(samples))
        n_normal = n - n_abnormal
    n_normal, n_abnormal = min(n_normal, len(normal)), min(n_abnormal, len(abnormal))
    return normal[:n_normal] + abnormal[:n_abnormal]


def compute_metrics(rows: list[dict]) -> dict:
    """`rows` need `gold` and `predicted` (None = no valid verdict, counted as wrong); `explanation` feeds the diagnostics."""
    confusion = {g: Counter() for g in LABELS}
    for r in rows:
        confusion[r["gold"]][r["predicted"] or "none"] += 1
    n = len(rows)
    correct = sum(confusion[g][g] for g in LABELS)
    gold_abn = sum(confusion["abnormal"].values())
    pred_abn = confusion["abnormal"]["abnormal"] + confusion["normal"]["abnormal"]
    tp = confusion["abnormal"]["abnormal"]
    # Diagnostics on the explanation text; the headline numbers above use `predicted` only.
    stated = [(r["gold"], stated_verdict(r.get("explanation"))) for r in rows]
    contradictions = sum(1 for r, (_, s) in zip(rows, stated) if s and r["predicted"] and s != r["predicted"])
    by_explanation = sum(1 for r, (g, s) in zip(rows, stated) if (s or r["predicted"]) == g)
    return {
        "n": n,
        "accuracy": correct / n if n else None,
        "abnormal_recall": tp / gold_abn if gold_abn else None,
        "abnormal_precision": tp / pred_abn if pred_abn else None,
        "confusion": {g: dict(confusion[g]) for g in LABELS},
        "parse_failures": sum(1 for r in rows if r["predicted"] is None),
        "contradictions": contradictions,  # explanation opens with the opposite verdict to `predicted`
        "accuracy_by_explanation": by_explanation / n if n else None,  # label read from the explanation where it has one
        "stubs": sum(1 for r in rows if is_stub(r.get("explanation"))),
        "unseen_citations": sum(1 for r in rows if cites_unseen(r.get("explanation"))),  # explanations citing the notes or the lookup
    }


def cache_key(config: Config, dataset: str | None = None) -> str:
    version = resolve_version(config.agent.prompt_version)  # `default` and its concrete name share a cache
    parts = [
        version,
        config.models.agent,
        str(config.llm.temperature),
        str(config.llm.reasoning_effort),
        hashlib.sha256(get_prompt(version).CACHE_TEXT.encode()).hexdigest()[:12],
    ]
    if graph_of(version) != "v0":  # tool agents: the step cap and the reference index change the result too (v0 keys stay as they were)
        parts.append(f"max_steps={config.agent.max_steps}")
        index = config.reference.index_path(dataset) if dataset else None
        parts.append(hashlib.sha256(index.read_bytes()).hexdigest()[:12] if index and index.exists() else "no-index")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["window_id"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def _usage(cb) -> dict:
    total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for usage in cb.usage_metadata.values():
        for k in total:
            total[k] += usage.get(k, 0)
    return total


def evaluate_samples(
    samples: list[Sample],
    evaluate: Callable,
    cache_path: Path,
    run_path: Path,
    max_workers: int,
    retry_stubs: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Run the agent on each sample. Returns (rows, errors); errors (API failures) are not cached.

    `retry_stubs` calls the agent again for cached verdicts whose explanation is a stub; the new row is
    appended to the cache and wins on the next load.
    """
    cache = _load_cache(cache_path)
    lock = threading.Lock()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    errors: list[dict] = []

    def record(row: dict, *, cacheable: bool) -> None:
        with lock:
            rows.append(row)
            with run_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            if cacheable:
                with cache_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")

    def work(sample: Sample) -> None:
        w = sample.window
        base = {"window_id": w.id, "dataset": w.dataset, "gold": sample.gold}
        if w.id in cache and not (retry_stubs and is_stub(cache[w.id].get("explanation"))):
            record({**cache[w.id], "cached": True}, cacheable=False)
            return
        try:
            from langchain_core.callbacks import get_usage_metadata_callback

            with get_usage_metadata_callback() as cb:
                verdict: Verdict = evaluate(w)
            row = {**base, "predicted": verdict.classification, "explanation": verdict.explanation,
                   "parse_failure": False, "usage": _usage(cb)}
            if getattr(verdict, "trace", None):  # tool agents say what they did
                row["trace"] = verdict.trace
        except VerdictParseError as exc:
            row = {**base, "predicted": None, "explanation": None, "parse_failure": True, "error": str(exc)}
        except Exception as exc:  # API / network failure: not a verdict, retried on the next run
            with lock:
                errors.append({**base, "error": f"{type(exc).__name__}: {exc}"})
            return
        record(row, cacheable=True)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fut in as_completed([pool.submit(work, s) for s in samples]):
            fut.result()
    return rows, errors


def print_metrics(metrics: dict, run_path: Path | None = None) -> None:
    def pct(x):
        return "n/a" if x is None else f"{x:.1%}"

    print(f"accuracy={pct(metrics['accuracy'])}  abnormal_recall={pct(metrics['abnormal_recall'])}  "
          f"abnormal_precision={pct(metrics['abnormal_precision'])}")
    print("confusion (rows = gold):")
    for g in LABELS:
        c = metrics["confusion"][g]
        print(f"  {g:9s} -> normal={c.get('normal', 0)}  abnormal={c.get('abnormal', 0)}  none={c.get('none', 0)}")
    print(f"explanation check: contradictions={metrics['contradictions']}  stubs={metrics['stubs']}  "
          f"accuracy_by_explanation={pct(metrics['accuracy_by_explanation'])}  (diagnostic; the headline accuracy is unchanged)")
    n_expl = metrics["n"] - metrics["parse_failures"]
    print(f"explanations citing the dataset notes or the reference lookup (the judge sees neither): "
          f"{metrics['unseen_citations']}/{n_expl} ({pct(metrics['unseen_citations'] / n_expl if n_expl else None)})")
    where = f"  results: {run_path}" if run_path else ""
    print(f"parse_failures={metrics['parse_failures']} (counted wrong)  cached={metrics.get('cached', 'n/a')}{where}")


def run(argv: list[str] | None = None, evaluate: Callable | None = None) -> dict:
    parser = argparse.ArgumentParser(prog="eval.accuracy")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--n", type=int, default=None, help="class-proportional sample size (default: all)")
    parser.add_argument("--abnormal-ratio", type=float, default=None, help="force this abnormal share in the sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--final", action="store_true", help="required to run the holdout split")
    parser.add_argument("--config", default=None)
    parser.add_argument("--prompt-version", default=None, help="`default` or a legacy version, e.g. classify-v0 (default: agent.prompt_version)")
    parser.add_argument("--model", default=None, help="LiteLLM proxy model name (default: models.agent)")
    parser.add_argument("--workers", type=int, default=None, help="concurrent calls (default: summary.max_workers)")
    parser.add_argument("--retry-stubs", action="store_true", help="call the agent again for cached verdicts whose explanation is a placeholder or cut off")
    args = parser.parse_args(argv)

    if args.split == "holdout" and not args.final:
        raise SystemExit("holdout is the final check; pass --final to run it")

    config = load_config(args.config) if args.config else load_config()
    if args.prompt_version:
        config.agent.prompt_version = args.prompt_version
    if args.model:
        config.models.agent = args.model
    if args.workers is not None:
        if args.workers < 1:
            raise SystemExit("--workers must be at least 1")
        config.summary.max_workers = args.workers
    version = resolve_version(config.agent.prompt_version)
    cfg = config.eval
    source = DatasetReplaySource(
        cfg.dataset_path(args.dataset), args.dataset, split=args.split, splits_dir=REPO_ROOT / cfg.splits_dir
    )
    samples = sample_windows(list(source.records()), args.n, args.abnormal_ratio, args.seed)
    if evaluate is None:
        from mt_agent.agent.versions import make_evaluator
        from mt_agent.llm.factory import get_chat_model

        evaluate = make_evaluator(get_chat_model("agent", config), version, config)

    results_dir = REPO_ROOT / cfg.results_dir
    key = cache_key(config, args.dataset)
    cache_path = results_dir / "cache" / f"{args.dataset}_{key}.jsonl"
    tag = f"{version}_{config.models.agent}".replace("/", "-")  # tells runs of different versions / models apart
    run_path = results_dir / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.dataset}_{args.split}_{tag}.jsonl"
    gold = Counter(s.gold for s in samples)
    print(f"{args.dataset}/{args.split}: agent={version} model={config.models.agent}, {len(samples)} windows (normal={gold['normal']}, abnormal={gold['abnormal']})")

    rows, errors = evaluate_samples(
        samples, evaluate, cache_path, run_path, config.summary.max_workers, retry_stubs=args.retry_stubs
    )
    metrics = compute_metrics(rows)
    metrics["api_errors"] = len(errors)
    metrics["cached"] = sum(1 for r in rows if r.get("cached"))

    print_metrics(metrics, run_path)
    if errors:
        print(f"WARNING: {len(errors)} windows hit API errors and are excluded from the metrics; rerun to retry them.")
        for e in errors[:3]:
            print(f"  {e['window_id']}: {e['error']}")
    return metrics


if __name__ == "__main__":
    run()
