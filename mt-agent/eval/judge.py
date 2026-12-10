"""Score the explanations in finished eval runs with the mt-dataset 5-criterion judge.

    python -m eval.judge eval_runs/runs/20261121-010223_bgl_dev_agent-v1.1_mimo-2.6-flash.jsonl --n 300
    python -m eval.judge RUN.jsonl [RUN.jsonl ...] --estimate      # count the judge calls, no network

The judge is the validated one from `../mt-dataset` (`src/review/validate_judge/judge.py`, final config
`deepseek-v4.1-flash`, temperature 0.25, prompt `deepseek_v7`, effort high). It is shown the window with the
agent's explanation in place of the reference one (per-line [normal]/[abnormal] tags on BGL and Thunderbird, the
frequency table on HDFS), and answers pass/fail on root cause, sequence summary, contrast, groundedness and
speculation. Needs LITELLM_API_KEY and LITELLM_API_BASE (`.env`) unless --estimate.

`--view raw` (default) shows the lines the agent saw (raw text, label column stripped). `--view templates` shows
the parsed templates (`CE sym <*>, at <*>, mask <*>`) the judge was validated on, but agent explanations cite node
ids, timestamps and values that only the raw lines carry, and the judge then fails every one of them as invented
(groundedness 0% on all three datasets). The judge prompt still calls the lines "parsed templates", so `raw` is a
deviation from the validated setup.

`--evidence tools` (default) also shows the judge what the agent's `template_stats` calls returned, recomputed offline
from the window, the call arguments in the run's `trace` and the committed reference index (no model calls), with one
paragraph saying that claims matching that output are grounded and not speculation. Without it the judge fails every
explanation that cites reference counts as "not traceable to a line". The judge prompt files in mt-dataset are not
touched: the paragraph and the output are inserted into the prompt text here, before "## EXPLANATION TO SCORE". This
changes what criteria 4 and 5 mean for such claims and has not been validated against the human gold set. A claim
that misstates the output (wrong count or class) should still fail; `--evidence none` is the unchanged judge.

Every window's reference explanation was judged the same way when the dataset was built, so the report puts the
agent's pass rates next to the reference's on the same windows. Judged windows are the same ones
`eval.accuracy --n N --seed S` samples when the run file covers the whole split.

Verdicts are cached per (window, explanation text, judge config, prompt), so reruns and interrupted runs never pay
twice. Judge failures (transport, unparseable reply) are not cached and are retried on the next run.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv

from eval.accuracy import sample_windows
from mt_agent.agent.graph import clean_explanation
from mt_agent.agent.graph_v1 import index_loader
from mt_agent.config import REPO_ROOT, load_config
from mt_agent.reference import profile_window
from mt_agent.sources.dataset_replay import DatasetReplaySource, strip_label_column

# The final config of mt-dataset (`production_judge.FINAL_CONFIG`); that script is not imported because it needs json_stream.
JUDGE_MODEL, JUDGE_TEMPERATURE, JUDGE_PROMPT, JUDGE_EFFORT = "deepseek-v4.1-flash", 0.25, "deepseek_v7", "high"
DEFAULT_MT_DATASET = REPO_ROOT.parent / "mt-dataset"

PROMPT_ANCHOR = "## EXPLANATION TO SCORE"  # the judge prompt's last section; the lookup output goes right before it
EVIDENCE_NOTE = (
    "The writer of the explanation could also call a lookup tool that reports how often each log template of this "
    "sequence occurs in a large separate collection of normal and abnormal sequences (lines and windows per class). Its "
    "output for this sequence is below. It is legitimate evidence in addition to the log lines. When you score "
    "criterion 4 (groundedness) and criterion 5 (speculation), a claim about how often a template occurs in normal or "
    "abnormal logs, and a conclusion drawn from those frequencies, is grounded and is not speculation if it matches "
    "this output. A claim that misstates the output (a wrong count or the wrong class) is still fabricated. Every "
    "other claim is scored exactly as before, and this output does not change what the log lines show."
)


def load_judge_lib(root: Path) -> SimpleNamespace:
    """Import the judge from a checkout of mt-dataset (its `src` package is not installed)."""
    root = root.resolve()
    if not (root / "src" / "review" / "validate_judge" / "judge.py").exists():
        raise SystemExit(f"mt-dataset not found at {root}; pass --mt-dataset <path>")
    sys.path.insert(0, str(root))
    from src.help_functions.review_criteria import CRITERIA_KEYS
    from src.review.validate_judge.gold import judge_view
    from src.review.validate_judge import judge as judge_module
    from src.review.validate_judge.judge import JudgeConfig, call_judge, item_fingerprint, prompt_fingerprint

    return SimpleNamespace(
        criteria=list(CRITERIA_KEYS), judge_view=judge_view, JudgeConfig=JudgeConfig, call_judge=call_judge,
        item_fingerprint=item_fingerprint, prompt_fingerprint=prompt_fingerprint, judge_module=judge_module,
    )


def install_evidence_prompt(lib) -> None:
    """Make the judge prompt carry `item["tool_evidence"]` (when set) as a section before the explanation.

    Wraps `build_prompt` of the mt-dataset judge module in this process only; the prompt files are not edited, and an item
    without evidence gets the unchanged prompt (so `prompt_fingerprint` and the cached verdicts of such items hold).
    """
    module = lib.judge_module
    if getattr(module.build_prompt, "evidence_wrapped", False):
        return
    original = module.build_prompt

    def build_prompt(config, item):
        prompt = original(config, item)
        evidence = item.get("tool_evidence")
        if not evidence:
            return prompt
        head, anchor, tail = prompt.user.partition(PROMPT_ANCHOR)
        if not anchor:
            raise RuntimeError(f"judge prompt has no {PROMPT_ANCHOR!r} section to put the lookup output before")
        section = f"## REFERENCE LOOKUP (evidence the writer also had)\n{EVIDENCE_NOTE}\n\n{evidence}\n\n"
        return dataclasses.replace(prompt, user=head + section + anchor + tail)

    build_prompt.evidence_wrapped = True
    module.build_prompt = build_prompt


def tool_evidence(window, tool_calls: list[dict], index) -> str | None:
    """What the agent's `template_stats` calls returned, rebuilt from the call arguments; None when it made none.

    The agent saw `json.dumps(profile_window(...))` per call, and the result depends only on the window, the `lines`
    argument and the index, so this is the same text without calling the model again.
    """
    parts = []
    for call in tool_calls:
        if call.get("name") != "template_stats" or call.get("error"):
            continue
        lines = call.get("args", {}).get("lines") or None
        shown = "the whole sequence" if lines is None else f"lines {lines}"
        parts.append(f"template_stats for {shown}:\n{json.dumps(profile_window(index, window, lines))}")
    return "\n\n".join(parts) or None


def read_run(path: Path) -> list[dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["window_id"]] = r
    return list(rows.values())


def select_rows(rows: list[dict], n: int | None, seed: int) -> list[dict]:
    """The same class-proportional sample `eval.accuracy` takes; parse failures take part in the sampling so the ids match."""
    stand_ins = [SimpleNamespace(gold=r["gold"], window=SimpleNamespace(id=r["window_id"])) for r in rows]
    by_id = {r["window_id"]: r for r in rows}
    return [by_id[s.window.id] for s in sample_windows(stand_ins, n, None, seed)]


def build_item(lib, record: dict, row: dict, classification: str, view: str = "raw") -> dict:
    """What the judge is shown: the dataset record with the agent's explanation (and, with `predicted`, its label).

    `raw` replaces the parsed templates by the raw lines the agent saw; the per-line tags still come from the raw lines' label column.
    """
    shown = {**record, "explanation": clean_explanation(row["explanation"])}
    if view == "raw":
        shown["input"] = [strip_label_column(row["dataset"], l) for l in record["metadata"]["raw_content"]["raw_log_sequence"]]
    if classification == "predicted":
        shown["classification"] = row["predicted"]
    return lib.judge_view(row["dataset"], shown)


def evidence_key(evidence: str | None) -> str:
    """Part of the cache key: the lookup output and the note wording that came with it ("-" when there is none)."""
    return hashlib.sha256((EVIDENCE_NOTE + evidence).encode()).hexdigest()[:12] if evidence else "-"


def reference_scores(record: dict, criteria: list[str]) -> dict | None:
    check = record.get("metadata", {}).get("hallucination-check") or {}
    scores = check.get("criteria_scores")
    if check.get("verification_status") != "verified" or not scores:
        return None
    return {k: bool(scores[k]) for k in criteria}


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def judge_items(items: dict[str, dict], judge_fn: Callable[[dict], dict], cache_path: Path, workers: int):
    """`items`: cache key -> judge input. Returns (verdicts by key, errors by key). Only successes are cached."""
    cache = load_cache(cache_path)
    verdicts = {k: cache[k] for k in items if k in cache}
    errors: dict[str, str] = {}
    todo = [k for k in items if k not in verdicts]
    if not todo:
        return verdicts, errors
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def work(key: str) -> None:
        try:
            payload = judge_fn(items[key])
        except Exception as exc:  # transport trouble or a reply that never parsed: retried next run
            with lock:
                errors[key] = f"{type(exc).__name__}: {str(exc)[:300]}"
            return
        row = {"key": key, "scores": payload["scores"], "evidence": payload["evidence"], "scratchpad": payload.get("scratchpad", "")}
        with lock:
            verdicts[key] = row
            with cache_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(work, k) for k in todo]):
            fut.result()
    return verdicts, errors


def rates(rows: list[dict], key: str, criteria: list[str]) -> dict:
    """Pass-all share and per-criterion pass rates over `rows` that have `key` scores."""
    scored = [r[key] for r in rows if r.get(key)]
    n = len(scored)
    out = {"n": n, "all": sum(all(s.values()) for s in scored) / n if n else None}
    for c in criteria:
        out[c] = sum(s[c] for s in scored) / n if n else None
    return out


def print_report(name: str, results: list[dict], criteria: list[str], skipped: Counter, errors: int) -> None:
    pct = lambda x: "  n/a" if x is None else f"{x:5.1%}"
    judged = [r for r in results if r.get("scores")]
    print(f"\n== {name}")
    print(f"judged {len(judged)} windows; no explanation (parse failure) {skipped['no_explanation']}; judge failures {errors}"
          f"; windows shown the agent's lookup output {sum(1 for r in judged if r.get('has_tool_evidence'))}")
    if not judged:
        return
    agent, ref = rates(judged, "scores", criteria), rates(judged, "reference_scores", criteria)
    print(f"{'':32s}{'agent':>8s}{'reference':>11s}   (reference: the dataset's explanation, same windows, n={ref['n']})")
    print(f"{'passed all five':32s}{pct(agent['all']):>8s}{pct(ref['all']):>11s}")
    for c in criteria:
        print(f"{c:32s}{pct(agent[c]):>8s}{pct(ref[c]):>11s}")
    print("by outcome (agent, passed all five):")
    groups = {
        "label correct": [r for r in judged if r["predicted"] == r["gold"]],
        "label wrong": [r for r in judged if r["predicted"] != r["gold"]],
        "gold normal": [r for r in judged if r["gold"] == "normal"],
        "gold abnormal": [r for r in judged if r["gold"] == "abnormal"],
    }
    for label, group in groups.items():
        g, gr = rates(group, "scores", criteria), rates(group, "reference_scores", criteria)
        print(f"  {label:16s} n={g['n']:4d}  agent {pct(g['all'])}  reference {pct(gr['all'])}")


def run(argv: list[str] | None = None, judge_fn: Callable[[dict], dict] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(prog="eval.judge")
    parser.add_argument("runs", nargs="+", help="run files from eval_runs/runs/")
    parser.add_argument("--n", type=int, default=300, help="windows per run file, class-proportional like eval.accuracy --n (0 = all)")
    parser.add_argument("--seed", type=int, default=0, help="the seed the eval run used (default 0)")
    parser.add_argument("--classification", choices=["gold", "predicted"], default="gold",
                        help="label the judge is told the sequence has: the gold one (a wrong verdict then fails) or the agent's own")
    parser.add_argument("--view", choices=["raw", "templates"], default="raw",
                        help="lines the judge sees: the raw lines the agent saw (default) or the parsed templates it was validated on")
    parser.add_argument("--evidence", choices=["tools", "none"], default="tools",
                        help="also show the judge what the agent's template_stats calls returned (default), or only the log lines")
    parser.add_argument("--estimate", action="store_true", help="only count the judge calls (and cached ones); no network")
    parser.add_argument("--workers", type=int, default=None, help="parallel judge calls (default: summary.max_workers)")
    parser.add_argument("--mt-dataset", default=str(DEFAULT_MT_DATASET), help="checkout of mt-dataset holding the judge")
    parser.add_argument("--model", default=JUDGE_MODEL)
    parser.add_argument("--temperature", type=float, default=JUDGE_TEMPERATURE)
    parser.add_argument("--prompt-id", default=JUDGE_PROMPT)
    parser.add_argument("--effort", default=JUDGE_EFFORT)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    load_dotenv()
    config = load_config(args.config) if args.config else load_config()
    lib = load_judge_lib(Path(args.mt_dataset))
    judge_cfg = lib.JudgeConfig(args.model, args.temperature, args.prompt_id, args.effort)
    prompt_fp = lib.prompt_fingerprint(judge_cfg.prompt_id)
    if args.evidence == "tools":
        install_evidence_prompt(lib)
    load_index = index_loader(config)
    workers = args.workers or config.summary.max_workers
    if judge_fn is None:
        judge_fn = lambda item: lib.call_judge(judge_cfg, item)
        if not args.estimate:
            import os

            for var in ("LITELLM_API_KEY", "LITELLM_API_BASE"):
                if not os.environ.get(var):
                    raise SystemExit(f"{var} is not set (put it in .env or export it)")

    out_dir = REPO_ROOT / config.eval.results_dir / "judge"
    pools: dict[str, dict[str, dict]] = {}
    windows: dict[str, dict] = {}
    everything: list[dict] = []
    total_calls = total_cached = 0
    for run_path in map(Path, args.runs):
        rows = read_run(run_path)
        chosen = select_rows(rows, args.n or None, args.seed)
        skipped = Counter()
        items: dict[str, dict] = {}
        meta: dict[str, dict] = {}
        for r in chosen:
            if not r.get("explanation"):
                skipped["no_explanation"] += 1
                continue
            ds = r["dataset"]
            if ds not in pools:
                path = config.eval.dataset_path(ds)
                pools[ds] = {rec["metadata"]["identity"]["id"]: rec for rec in json.loads(path.read_text())}
                windows[ds] = {s.window.id: s.window for s in DatasetReplaySource(path, ds).load_pool()}
            record = pools[ds][r["window_id"]]
            item = build_item(lib, record, r, args.classification, args.view)
            evidence = None
            if args.evidence == "tools" and r.get("trace"):
                evidence = tool_evidence(windows[ds][r["window_id"]], r["trace"].get("tool_calls", []), load_index(ds))
                item["tool_evidence"] = evidence
            key = f"{r['window_id']}|{lib.item_fingerprint(item)}|{evidence_key(evidence)}|{judge_cfg.key}|{prompt_fp}"
            items[key] = item
            meta[key] = {"window_id": r["window_id"], "dataset": ds, "gold": r["gold"], "predicted": r["predicted"],
                         "has_tool_evidence": evidence is not None, "reference_scores": reference_scores(record, lib.criteria)}
        # one cache file per dataset and judge config: windows from different runs share it, keys keep them apart
        datasets = {m["dataset"] for m in meta.values()} or {"none"}
        cache_path = out_dir / "cache" / f"{'-'.join(sorted(datasets))}_{judge_cfg.key}.jsonl"
        cached_keys = load_cache(cache_path).keys()
        n_cached = sum(1 for k in items if k in cached_keys)
        print(f"{run_path.name}: {len(chosen)} windows chosen, {len(items)} to judge ({n_cached} cached, {len(items) - n_cached} new calls)")
        total_calls += len(items) - n_cached
        total_cached += n_cached
        if args.estimate:
            continue

        verdicts, errors = judge_items(items, judge_fn, cache_path, workers)
        results = []
        for key, m in meta.items():
            v = verdicts.get(key)
            results.append({**m, "scores": v["scores"] if v else None,
                            "fail_evidence": {c: v["evidence"][c] for c, ok in v["scores"].items() if not ok} if v else None,
                            "error": errors.get(key)})
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{run_path.stem}_judge-n{args.n}-{args.classification}-{args.view}{'-tools' if args.evidence == 'tools' else ''}.jsonl"
        out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
        print_report(run_path.name, results, lib.criteria, skipped, len(errors))
        for key, msg in list(errors.items())[:3]:
            print(f"  judge failed for {meta[key]['window_id']}: {msg}")
        print(f"per-window verdicts and fail reasons: {out_path}")
        everything += results
    if args.estimate:
        print(f"\n{total_calls} new judge calls ({total_cached} already cached), judge {judge_cfg.model}, classification={args.classification}, view={args.view}, evidence={args.evidence}")
    return everything


if __name__ == "__main__":
    run()
