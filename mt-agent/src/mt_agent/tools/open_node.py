"""Tool: open a tree node (the summarizer's escape hatch): a parent shows its children's verdicts, a leaf shows its raw lines."""
from mt_agent.store.base import Store
from mt_agent.tools.registry import register


def _summary(node) -> dict:
    return {
        "node_id": node.id,
        "level": node.level,
        "classification": node.verdict.classification,
        "explanation": node.verdict.explanation,
        "windows": node.normal_count + node.abnormal_count,
        "abnormal_windows": node.abnormal_count,
        "start": node.start_ts,
        "end": node.end_ts,
    }


@register("open_node")
def open_node(store: Store, node_id: str) -> dict:
    """What is below `node_id`. `store` is bound by the summarizer loop; only `node_id` is the model's argument.

    A parent returns its children's verdicts (`children`, in order, each with its own `node_id` to open further). A leaf returns
    its verdict and the window's raw lines, numbered from 1 as the agent that judged it saw them. Raises `ValueError` for an
    unknown node or a leaf whose window was not stored.
    """
    node = store.get_node(node_id)
    if node is None:
        raise ValueError(f"unknown node {node_id!r}")
    if node.level > 0 or node.child_ids:
        return {**_summary(node), "children": [_summary(c) for c in store.children(node_id)]}
    window = store.get_window(node.dataset, node.window_id) if node.window_id else None
    if window is None:
        raise ValueError(f"the raw lines of node {node_id!r} were not stored")
    return {**_summary(node), "lines": [{"line": i, "text": text} for i, text in enumerate(window.raw_lines, 1)]}
