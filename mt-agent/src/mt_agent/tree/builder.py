"""The reverse tree: leaves at the bottom, every `fan_in` consecutive nodes combined into one parent, repeated until one node is left.

The summarizer reads the children's verdicts only, never raw logs; `open_node` is the escape hatch for evidence. The right
edge is open: a last group with fewer than `fan_in` children (but at least two) is summarized as a partial parent, a last
group of one is carried up to the next level unchanged. The tree never reaches a final root while logs keep arriving; adding
windows later makes new parents on the right and leaves the old nodes in the store.

Node ids are hashes of what produced the node (leaf: dataset, window, agent version and model; parent: the child ids,
summarizer version and model), so the whole layout of a tree is known before any LLM call and finished nodes are found again.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from mt_agent.schemas.models import TreeNode, Verdict, Window
from mt_agent.store.base import Store

Summarizer = Callable[[list[TreeNode]], Verdict]


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def leaf_id(dataset: str, window_id: str, producer: str) -> str:
    return _digest("leaf", dataset, window_id, producer)


def parent_id(child_ids: Sequence[str], producer: str) -> str:
    return _digest("parent", producer, *child_ids)


def leaf_node(window: Window, verdict: Verdict, producer: str) -> TreeNode:
    abnormal = verdict.classification == "abnormal"
    return TreeNode(
        id=leaf_id(window.dataset, window.id, producer), level=0, verdict=Verdict(**verdict.model_dump()),
        dataset=window.dataset, producer=producer, window_id=window.id, start_ts=window.start_ts, end_ts=window.end_ts,
        normal_count=0 if abnormal else 1, abnormal_count=1 if abnormal else 0,
    )


def combine(children: list[TreeNode], summarize: Summarizer, producer: str) -> TreeNode:
    """One parent over `children` (in order): the summarizer's verdict, plus counts and time span computed here, not by the LLM."""
    if len(children) < 2:
        raise ValueError("a parent needs at least two children")
    verdict = summarize(children)
    starts = [c.start_ts for c in children if c.start_ts]
    ends = [c.end_ts for c in children if c.end_ts]
    return TreeNode(
        id=parent_id([c.id for c in children], producer),
        level=1 + max(c.level for c in children),
        verdict=Verdict(**verdict.model_dump()),
        dataset=children[0].dataset,
        producer=producer,
        child_ids=[c.id for c in children],
        start_ts=min(starts) if starts else None,  # timestamps compare as text, which is chronological for the dataset formats
        end_ts=max(ends) if ends else None,
        normal_count=sum(c.normal_count for c in children),
        abnormal_count=sum(c.abnormal_count for c in children),
        novel_count=sum(c.novel_count for c in children) if all(c.novel_count is not None for c in children) else None,
    )


def rule_contradiction(node: TreeNode) -> str | None:
    """The datasets call a sequence abnormal when any line is; a parent that disagrees with its counts is flagged, not corrected."""
    if node.verdict.classification == "normal" and node.abnormal_count:
        return f"{node.id}: classified normal but {node.abnormal_count} of {node.normal_count + node.abnormal_count} windows below it are abnormal"
    if node.verdict.classification == "abnormal" and not node.abnormal_count:
        return f"{node.id}: classified abnormal but none of the {node.normal_count} windows below it is"
    return None


@dataclass(frozen=True)
class Group:
    id: str
    child_ids: tuple[str, ...]


def layout(leaf_ids: Sequence[str], fan_in: int, producer: str) -> list[list[Group]]:
    """The parents to build, bottom-up: one list of groups per round. Groups of a round are independent of each other."""
    if fan_in < 2:
        raise ValueError("fan_in must be at least 2")
    rounds: list[list[Group]] = []
    current = list(leaf_ids)
    while len(current) > 1:
        groups: list[Group] = []
        upper: list[str] = []
        for i in range(0, len(current), fan_in):
            chunk = current[i : i + fan_in]
            if len(chunk) == 1:  # a lone node on the right edge waits for the next round
                upper.append(chunk[0])
                continue
            group = Group(parent_id(chunk, producer), tuple(chunk))
            groups.append(group)
            upper.append(group.id)
        rounds.append(groups)
        current = upper
    return rounds


@dataclass
class BuildResult:
    top: TreeNode
    created: list[TreeNode] = field(default_factory=list)
    reused: int = 0  # parents found in the store


def build_tree(
    leaves: list[TreeNode],
    fan_in: int,
    summarize: Summarizer,
    store: Store,
    producer: str,
    max_workers: int = 1,
    on_new: Callable[[TreeNode], None] | None = None,
) -> BuildResult:
    """Parents for `leaves` (already in order) up to the top node. Every parent is stored as soon as it is made, so an
    interrupted run continues where it stopped; parents already in the store are reused.

    `on_new` is called (from a worker thread, so it must be thread-safe) with each parent right after it is stored."""
    if not leaves:
        raise ValueError("no leaves to build a tree from")
    nodes = {n.id: n for n in leaves}
    result = BuildResult(top=leaves[0])

    def make(group: Group) -> tuple[TreeNode, bool]:
        existing = store.get_node(group.id)
        if existing is not None:
            return existing, False
        node = combine([nodes[c] for c in group.child_ids], summarize, producer)
        store.put_node(node)
        if on_new is not None:
            on_new(node)
        return node, True

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for groups in layout([n.id for n in leaves], fan_in, producer):
            for node, is_new in pool.map(make, groups):
                nodes[node.id] = node
                if is_new:
                    result.created.append(node)
                else:
                    result.reused += 1
                result.top = node
    return result
