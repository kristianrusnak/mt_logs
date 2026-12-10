"""S: turns a user scope ("last=200") into a summary.

Plan: find which tree nodes already exist in the store -> run the agent on missing windows (parallel, `summary.max_workers`)
-> build parents level by level -> return the top node. Lazy: nothing runs until asked, and the plan (how many LLM calls it
will take) is known before the first call because node ids are derived from their inputs (see `tree/builder.py`).
Asks for confirmation when more than `summary.confirm_above_windows` windows still have to be evaluated.

This module knows no LLM: it is given `evaluate` (window -> Verdict) and `summarize` (children -> Verdict).
"""
from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

from mt_agent.schemas.models import TreeNode, TreeRecord, Verdict, Window
from mt_agent.store.base import Store
from mt_agent.tree.builder import Summarizer, build_tree, layout, leaf_id, leaf_node, rule_contradiction

Evaluator = Callable[[Window], Verdict]


@dataclass(frozen=True)
class Scope:
    text: str
    kind: str  # "last" | "first" | "sample" | "ids" | "all"
    n: int | None = None
    ids: tuple[str, ...] = ()
    seed: int = 0  # sample only


def parse_scope(text: str) -> Scope:
    """`last=N` (the N newest windows), `first=N`, `sample=N[:seed]` (the first N windows of a seeded shuffle), `ids=a,b,c`
    (those windows, in source order) or `all`."""
    text = text.strip()
    if text == "all":
        return Scope(text, "all")
    kind, sep, value = text.partition("=")
    if kind == "sample" and sep:
        count, has_seed, seed = value.partition(":")
        if not count.isdigit() or int(count) < 1 or (has_seed and not seed.isdigit()):
            raise ValueError(f"scope {text!r}: sample= needs a positive number, optionally followed by :seed")
        return Scope(text, "sample", n=int(count), seed=int(seed or 0))
    if kind in ("last", "first") and sep:
        if not value.isdigit() or int(value) < 1:
            raise ValueError(f"scope {text!r}: {kind}= needs a positive number")
        return Scope(text, kind, n=int(value))
    if kind == "ids" and sep:
        ids = tuple(i for i in (p.strip() for p in value.split(",")) if i)
        if not ids:
            raise ValueError(f"scope {text!r}: ids= needs at least one window id")
        return Scope(text, "ids", ids=ids)
    raise ValueError(f"unknown scope {text!r}; use last=N, first=N, sample=N, ids=a,b,c or all")


def select_windows(windows: Iterable[Window], scope: Scope) -> list[Window]:
    """The windows of the scope in source order, without duplicates. A replayed dataset has no real timeline, so source order
    stands for time. The exception is `sample=N`: the dev and holdout files are sorted by class, so it takes the first N windows
    of a seeded shuffle instead, which mixes the classes at their natural share. A bigger N extends a smaller one with the same
    seed (the shuffle is of the sorted ids, so it does not depend on source order), which keeps finished leaves and parents."""
    seen: set[str] = set()
    ordered = [w for w in windows if not (w.id in seen or seen.add(w.id))]
    if scope.kind == "all":
        return ordered
    if scope.kind == "last":
        return ordered[-scope.n :]
    if scope.kind == "first":
        return ordered[: scope.n]
    if scope.kind == "sample":
        shuffled = sorted(ordered, key=lambda w: w.id)
        random.Random(f"sample:{scope.seed}").shuffle(shuffled)
        return shuffled[: scope.n]
    wanted = set(scope.ids)
    missing = wanted - {w.id for w in ordered}
    if missing:
        raise ValueError(f"windows not in the source: {sorted(missing)[:5]}")
    return [w for w in ordered if w.id in wanted]


@dataclass
class Plan:
    windows: list[Window]
    missing: list[Window]  # windows the agent still has to judge
    parents: int  # parents in the tree
    missing_parents: int

    @property
    def llm_calls(self) -> int:
        """At least this many calls: one per missing window and per missing parent; tool rounds and retries come on top."""
        return len(self.missing) + self.missing_parents

    def describe(self) -> str:
        return (
            f"{len(self.windows)} windows ({len(self.windows) - len(self.missing)} cached, {len(self.missing)} to judge), "
            f"{self.parents} parents ({self.missing_parents} to summarize): at least {self.llm_calls} LLM calls"
        )


def make_plan(windows: list[Window], store: Store, fan_in: int, agent_producer: str, summarizer_producer: str) -> Plan:
    missing = [w for w in windows if store.get_node(leaf_id(w.dataset, w.id, agent_producer)) is None]
    groups = [g for groups in layout([leaf_id(w.dataset, w.id, agent_producer) for w in windows], fan_in, summarizer_producer) for g in groups]
    return Plan(windows, missing, len(groups), sum(1 for g in groups if store.get_node(g.id) is None))


class ConfirmationNeeded(RuntimeError):
    """The plan is bigger than `summary.confirm_above_windows` and nobody confirmed it."""

    def __init__(self, plan: Plan, limit: int) -> None:
        super().__init__(f"{len(plan.missing)} windows to judge is above the confirmation limit of {limit}: {plan.describe()}")
        self.plan = plan


class LeafFailures(RuntimeError):
    """Some windows could not be judged (API error, no valid verdict). Judged ones are stored; a rerun retries the others."""

    def __init__(self, failures: dict[str, str]) -> None:
        first = next(iter(failures.items()))
        super().__init__(f"{len(failures)} windows could not be judged (first: {first[0]}: {first[1]})")
        self.failures = failures


@dataclass
class Outcome:
    top: TreeNode
    plan: Plan
    leaves: int  # windows in the tree
    created: list[TreeNode] = field(default_factory=list)  # parents made in this run
    skipped: dict[str, str] = field(default_factory=dict)  # windows left out (`skip_failed`)
    flags: list[str] = field(default_factory=list)  # new parents whose classification contradicts their counts


def summarize_scope(
    windows: Iterable[Window],
    scope: str,
    *,
    store: Store,
    evaluate: Evaluator,
    summarize: Summarizer,
    agent_producer: str,
    summarizer_producer: str,
    fan_in: int,
    max_workers: int = 1,
    confirm_above: int = 200,
    confirm: Callable[[Plan], bool] | None = None,
    skip_failed: bool = False,
    log: Callable[[str], None] = lambda _: None,
    progress: Callable[[int, int], None] | None = None,
) -> Outcome:
    """Build (or extend) the tree for `scope` over `windows` and return its top node.

    `confirm` is asked once when more than `confirm_above` windows have to be judged; without it, such a plan raises
    `ConfirmationNeeded`. Judged windows and finished parents are stored as they are made, so an interrupted run continues.

    `progress(done, total)` is called once at the start and after every window judged (or failed) and parent made, with
    `total` = `plan.llm_calls`; calls are serialized, so it needs no locking. Skipped windows can leave `done` short of `total`.
    """
    selected = select_windows(windows, parse_scope(scope))
    if not selected:
        raise ValueError(f"scope {scope!r} selects no windows")
    plan = make_plan(selected, store, fan_in, agent_producer, summarizer_producer)
    log(f"plan: {plan.describe()}")
    if len(plan.missing) > confirm_above and not (confirm and confirm(plan)):
        raise ConfirmationNeeded(plan, confirm_above)

    failures: dict[str, str] = {}
    done = 0
    lock = threading.Lock()
    started = time.monotonic()
    steps = 0
    steps_lock = threading.Lock()

    def tick() -> None:
        nonlocal steps
        if progress is None:
            return
        with steps_lock:
            steps += 1
            progress(steps, plan.llm_calls)

    if progress is not None:
        progress(0, plan.llm_calls)

    def leaf_of(window: Window) -> TreeNode | None:
        nonlocal done
        existing = store.get_node(leaf_id(window.dataset, window.id, agent_producer))
        if existing is not None:
            if store.get_window(window.dataset, window.id) is None:  # judged elsewhere: keep the raw lines for `open_node`
                store.put_window(window)
            return existing
        try:
            node = leaf_node(window, evaluate(window), agent_producer)
        except Exception as exc:  # no valid verdict or an API failure: not cached, retried on the next run
            with lock:
                failures[window.id] = f"{type(exc).__name__}: {exc}"
            tick()
            return None
        store.put_window(window)  # the raw lines, so `open_node` works on a stored tree
        store.put_node(node)
        with lock:
            done += 1
            if done % 10 == 0 or done == len(plan.missing):
                log(f"judged {done}/{len(plan.missing)} windows ({time.monotonic() - started:.0f}s)")
        tick()
        return node

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        leaves = list(pool.map(leaf_of, selected))
    if failures and not skip_failed:
        raise LeafFailures(failures)
    kept = [n for n in leaves if n is not None]
    if not kept:
        raise LeafFailures(failures)

    if len(kept) > 1:
        log(f"building the tree over {len(kept)} windows, {fan_in} children per parent")
    result = build_tree(kept, fan_in, summarize, store, summarizer_producer, max_workers, on_new=lambda _: tick())
    store.put_tree(TreeRecord(
        root_id=result.top.id, dataset=kept[0].dataset, scope=scope, fan_in=fan_in, n_windows=len(kept),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    ))
    return Outcome(
        top=result.top, plan=plan, leaves=len(kept), created=result.created, skipped=failures,
        flags=[f for f in map(rule_contradiction, result.created) if f],
    )
