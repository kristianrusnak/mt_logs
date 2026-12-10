"""Entry point: `python -m mt_agent.cli evaluate --source bgl --scope last=100` (or the `mt-agent` script).

    evaluate   build (or extend) the summary tree for a scope of windows and print its top node (or, with --progress, a progress bar)
    show       print a stored tree
    trees      list the stored trees
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from mt_agent.config import REPO_ROOT, Config, load_config
from mt_agent.progress import Progress
from mt_agent.schemas.models import TreeNode, Verdict, Window
from mt_agent.store import Store, open_store
from mt_agent.summary.orchestrator import ConfirmationNeeded, LeafFailures, Plan, summarize_scope


def fan_in_arg(text: str) -> int:
    value = int(text)
    if value < 2:
        raise argparse.ArgumentTypeError("a parent needs at least two children")
    return value


def span(node: TreeNode) -> str:
    return f"{node.start_ts} .. {node.end_ts}" if node.start_ts or node.end_ts else "no timestamps"


def headline(node: TreeNode) -> str:
    windows = node.normal_count + node.abnormal_count
    kind = f"leaf {node.window_id}" if node.level == 0 else f"level {node.level}, {len(node.child_ids)} children"
    return f"{node.verdict.classification.upper()}  {kind}  {windows} windows, {node.abnormal_count} abnormal  [{node.id}]"


def print_node(node: TreeNode, indent: int = 0, full: bool = True) -> None:
    pad = "  " * indent
    text = node.verdict.explanation
    if not full and len(text) > 110:
        text = text[:107].rstrip() + "..."
    print(f"{pad}{headline(node)}")
    print(f"{pad}  {span(node)}")
    print(f"{pad}  {text}")


def print_tree(store: Store, node: TreeNode, depth: int, full: bool, indent: int = 0) -> None:
    print_node(node, indent, full or indent == 0)
    if depth > 0:
        for child in store.children(node.id):
            print_tree(store, child, depth - 1, full, indent + 1)


def _lazy(build: Callable[[], Callable]) -> Callable:
    """Build the chat model on first use, so a run that finds everything in the store needs no credentials."""
    made: list[Callable] = []

    def call(arg):
        if not made:
            made.append(build())
        return made[0](arg)

    return call


def make_confirm(yes: bool) -> Callable[[Plan], bool] | None:
    if yes:
        return lambda plan: True
    if not sys.stdin.isatty():
        return None

    def ask(plan: Plan) -> bool:
        return input(f"{plan.describe()}\nProceed? [y/N] ").strip().lower() in ("y", "yes")

    return ask


def apply_overrides(config: Config, args: argparse.Namespace) -> Config:
    if args.prompt_version:
        config.agent.prompt_version = args.prompt_version
    if args.model:
        config.models.agent = args.model
    if args.summarizer_model:
        config.models.summarizer = args.summarizer_model
    if args.summarizer_version:
        config.tree.summarizer_version = args.summarizer_version
    if args.fan_in:
        config.tree.fan_in = args.fan_in
    if args.workers is not None:
        if args.workers < 1:
            raise SystemExit("--workers must be at least 1")
        config.summary.max_workers = args.workers
    return config


def cmd_evaluate(args: argparse.Namespace, config: Config, store: Store, evaluate: Callable[[Window], Verdict] | None, summarize: Callable | None) -> None:
    from mt_agent.agent.prompts import resolve_version
    from mt_agent.sources.dataset_replay import DatasetReplaySource
    from mt_agent.tree.summary_versions import get_summary_prompt

    if args.split == "holdout" and not args.final:
        raise SystemExit("holdout is the final check; pass --final to run it")
    version = resolve_version(config.agent.prompt_version)
    try:
        summary_prompt = get_summary_prompt(config.tree.summarizer_version)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    cfg = config.eval
    source = DatasetReplaySource(cfg.dataset_path(args.source), args.source, split=args.split, splits_dir=REPO_ROOT / cfg.splits_dir)
    if evaluate is None:
        def build_agent():
            from mt_agent.agent.versions import make_evaluator
            from mt_agent.llm.factory import get_chat_model

            return make_evaluator(get_chat_model("agent", config), version, config)

        evaluate = _lazy(build_agent)
    if summarize is None:
        def build_summarizer():
            from mt_agent.llm.factory import get_chat_model
            from mt_agent.tree.summarizer import make_summarizer

            return make_summarizer(get_chat_model("summarizer", config), store, config)

        summarize = _lazy(build_summarizer)

    reporter = Progress(log_file=args.log_file) if (args.progress or args.log_file) else None

    def say(line: str, *, always: bool = True) -> None:
        """Print a line (with --progress only the ones that are not progress noise) and keep it in the log file."""
        if reporter:
            reporter.note(line)
        if always or not args.progress:
            print(line)

    say(f"{args.source}/{args.split}: scope={args.scope} fan_in={config.tree.fan_in} agent={version}@{config.models.agent} "
        f"summarizer={summary_prompt.VERSION}@{config.models.summarizer}")
    try:
        outcome = summarize_scope(
            source.windows(), args.scope, store=store, evaluate=evaluate, summarize=summarize,
            agent_producer=f"{version}@{config.models.agent}", summarizer_producer=f"{summary_prompt.VERSION}@{config.models.summarizer}",
            fan_in=config.tree.fan_in, max_workers=config.summary.max_workers, confirm_above=config.summary.confirm_above_windows,
            confirm=make_confirm(args.yes), skip_failed=args.skip_failed,
            log=lambda line: say(line, always=line.startswith("plan:")),
            progress=reporter if args.progress else None,
        )
    except ConfirmationNeeded as exc:
        _fail(reporter, f"{exc}\nPass --yes to run it.")
    except LeafFailures as exc:
        for window_id, error in list(exc.failures.items())[:5]:
            say(f"  {window_id}: {error}")
        _fail(reporter, f"{exc}\nJudged windows are stored; rerun to retry the others, or pass --skip-failed to leave them out.")
    except ValueError as exc:
        _fail(reporter, str(exc))
    finally:
        if reporter:
            reporter.finish()

    if args.progress:  # the verdicts stay in the store; the terminal gets numbers only
        top = outcome.top
        say(f"done: {outcome.leaves} windows ({top.abnormal_count} abnormal), {len(outcome.created)} new parents, "
            f"top {top.id} {top.verdict.classification.upper()}, db {config.store.url}")
        if outcome.skipped:
            say(f"WARNING: {len(outcome.skipped)} windows could not be judged and are not in the tree")
        if outcome.flags:
            say(f"WARNING: {len(outcome.flags)} new parents contradict their counts (ids in the log file)")
            for flag in outcome.flags:
                reporter.note(f"WARNING: {flag}")
        return
    print()
    print_node(outcome.top)
    say(f"\n{outcome.leaves} windows, {len(outcome.created)} new parents, db {config.store.url}")
    if outcome.skipped:
        say(f"WARNING: {len(outcome.skipped)} windows could not be judged and are not in the tree: {', '.join(list(outcome.skipped)[:5])}")
    for flag in outcome.flags:
        say(f"WARNING: {flag}")
    say(f"Inspect it with: python -m mt_agent.cli show {outcome.top.id}")


def _fail(reporter: Progress | None, message: str) -> None:
    if reporter:
        reporter.note(f"FAILED: {message}")
    raise SystemExit(message) from None


def cmd_show(args: argparse.Namespace, store: Store) -> None:
    node_id = args.node_id
    if node_id is None:
        trees = store.list_trees()
        if not trees:
            raise SystemExit("no stored trees yet; build one with `evaluate`")
        node_id = trees[0].root_id
    node = store.get_node(node_id)
    if node is None:
        raise SystemExit(f"unknown node {node_id!r}")
    print_tree(store, node, args.depth, args.full)


def cmd_trees(store: Store) -> None:
    trees = store.list_trees()
    if not trees:
        print("no stored trees yet")
    for t in trees:
        print(f"{t.created_at}  {t.dataset:12} {t.scope:12} {t.n_windows:>6} windows  fan_in={t.fan_in}  top={t.root_id}")


def main(argv: list[str] | None = None, evaluate: Callable[[Window], Verdict] | None = None, summarize: Callable | None = None) -> None:
    """`evaluate` and `summarize` replace the LLM-backed ones (tests)."""
    parser = argparse.ArgumentParser(prog="mt-agent")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="config file (default: config/default.yaml)")
    common.add_argument("--store", default=None, help="store URL (default: store.url), e.g. sqlite:///other.db")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", parents=[common], help="Build (or extend) the summary tree for a scope of windows and print its top node")
    ev.add_argument("--source", required=True, help="dataset: bgl, hdfs, thunderbird")
    ev.add_argument("--scope", required=True,
                    help="last=N, first=N, ids=a,b,c or all (in source order), or sample=N[:seed] (first N of a seeded shuffle: mixed classes, nested)")
    ev.add_argument("--split", choices=["dev", "holdout"], default="dev")
    ev.add_argument("--final", action="store_true", help="required to run the holdout split")
    ev.add_argument("--fan-in", type=fan_in_arg, default=None, help="children per parent, at least 2 (default: tree.fan_in)")
    ev.add_argument("--prompt-version", default=None, help="agent prompt version (default: agent.prompt_version)")
    ev.add_argument("--model", default=None, help="model of the agent that judges windows (default: models.agent)")
    ev.add_argument("--summarizer-model", default=None, help="model of the summarizer (default: models.summarizer)")
    ev.add_argument("--summarizer-version", default=None, help="summarizer prompt version, e.g. summary-v1.1 (default: tree.summarizer_version)")
    ev.add_argument("--workers", type=int, default=None, help="concurrent calls (default: summary.max_workers)")
    ev.add_argument("--yes", action="store_true", help="do not ask before a big run (summary.confirm_above_windows)")
    ev.add_argument("--skip-failed", action="store_true", help="build the tree without windows that could not be judged")
    ev.add_argument("--progress", action="store_true", help="show a progress bar and one summary line instead of the plan log and the top node")
    ev.add_argument("--log-file", default=None, help="append what happened (plan, progress milestones, summary, warnings; no explanations) to this file")

    show = sub.add_parser("show", parents=[common], help="Print a stored tree")
    show.add_argument("node_id", nargs="?", help="node to start from (default: top of the newest tree)")
    show.add_argument("--depth", type=int, default=1, help="levels below the node to print (default 1)")
    show.add_argument("--full", action="store_true", help="whole explanations below the first node")

    sub.add_parser("trees", parents=[common], help="List the stored trees")

    args = parser.parse_args(argv)
    config = load_config(args.config) if args.config else load_config()
    config = apply_overrides(config, args) if args.command == "evaluate" else config
    if args.store:
        config.store.url = args.store
    store = open_store(config.store.url)
    try:
        if args.command == "evaluate":
            cmd_evaluate(args, config, store, evaluate, summarize)
        elif args.command == "show":
            cmd_show(args, store)
        else:
            cmd_trees(store)
    finally:
        store.close()


if __name__ == "__main__":
    main()
