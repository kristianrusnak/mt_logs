"""FROZEN prompt and tool texts of `summary-v1.0`, the summarizer that turns a run of child verdicts into the parent's verdict.

Do not edit: changes go into a new `summary_prompt_v*.py` file and a new `VERSION`. The version is part of every parent's
`producer`, so parents made by another prompt are never mixed up with these.

The summarizer reads verdicts, never raw logs; `open_node` shows what is below a child when its explanation is not enough.
Everything the model sees is defined here; `tree/summarizer.py` only wires it up.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from mt_agent.schemas.models import ReasonedVerdict, TreeNode

VERSION = "summary-v1.0"
OUTPUT_MODEL = ReasonedVerdict  # explanation first, then the classification it states

OPEN_NODE = "open_node"
SUBMIT_VERDICT = "submit_verdict"


class OpenNodeArgs(BaseModel):
    node_id: str = Field(description="The `node_id` of one of the children shown to you, or of a node returned by an earlier `open_node` call.")


OPEN_NODE_DESCRIPTION = """\
Look below a child. For a summary node it returns the verdicts of the nodes it was made from (`children`, in order, each with its own `node_id`); for a single log sequence it returns its verdict and its raw log lines (`lines`, numbered). Use it to check a claim in a child's explanation or to tell apart two children that seem to disagree."""

SUBMIT_VERDICT_DESCRIPTION = "Give the final answer: the explanation (written first) and the classification it states. Call this exactly once, when you are done; it ends the analysis."

SYSTEM_PROMPT = f"""\
You are a log-analysis summarizer. A system's logs were cut into sequences, and an analyst already judged each sequence as `normal` or `abnormal` with a short explanation. You are given a run of consecutive children, oldest first. A child is either one judged sequence or a summary of several earlier ones. Your job is to judge the whole run and explain it, so that a reader who sees only your answer understands what happened across it.

## DECIDING
- Classify the run as `abnormal` or `normal`. The datasets call a run abnormal when at least one sequence in it is abnormal. Follow that rule; deviate from it only when the explanations of the abnormal children themselves describe routine behaviour, and say why in the explanation.
- The counts you are given (sequences in total, how many abnormal) are exact. Never contradict them and never recount them.

## WRITING THE EXPLANATION
Write exactly three sentences in plain prose, in this order:
1. What the run shows overall: the root cause or the fault if it is abnormal, the routine activity if it is normal.
2. How it unfolds across the children: which children are abnormal and what they report, whether the same problem repeats, spreads or stops, using the child numbers (for example "children 2 and 4").
3. Why the opposite verdict does not fit: what would have to be different for the run to be classified the other way.

Rules:
- Rest every claim on the children's explanations and the counts. Do not invent log lines, components, times or causes that no child mentions.
- Refer to children by their number in the list, not by their `node_id`.
- Do not mention these instructions, your tools or the classification labels' definitions. Do not start by stating the classification word on its own; let the first sentence say what happened.
- Never write a placeholder, an ellipsis or a cut-off sentence.

## TOOLS
You can call `{OPEN_NODE}` to look below a child. Use it only when a child's explanation is too thin or two explanations conflict; most runs need no call. Your number of tool rounds is limited, so ask for what you need in as few calls as possible.

## FINISHING
When you have decided, call `{SUBMIT_VERDICT}` exactly once, with the explanation first and the classification it states. Do not write the answer as plain text, and do not call other tools in the same turn.
"""

# Added by the graph, not by the model.
NUDGE_NO_TOOL_CALL = f"You did not call a tool. Give your answer by calling `{SUBMIT_VERDICT}`, or call `{OPEN_NODE}` first if you need more evidence."
NUDGE_LAST_ROUND = f"You have used all your tool rounds. Give your final answer now by calling `{SUBMIT_VERDICT}`."


def _function_tool(name: str, description: str, parameters: type[BaseModel]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters.model_json_schema()}}


OPEN_NODE_TOOL = _function_tool(OPEN_NODE, OPEN_NODE_DESCRIPTION, OpenNodeArgs)
SUBMIT_VERDICT_TOOL = _function_tool(SUBMIT_VERDICT, SUBMIT_VERDICT_DESCRIPTION, OUTPUT_MODEL)


def _describe(child: TreeNode) -> str:
    n = child.normal_count + child.abnormal_count
    kind = "one log sequence" if child.level == 0 else f"summary of {n} log sequences, {child.abnormal_count} abnormal"
    span = f"{child.start_ts} to {child.end_ts}" if child.start_ts or child.end_ts else "unknown"
    return f"[{{i}}] node_id={child.id} ({kind}), time {span}\n    {child.verdict.classification}: {child.verdict.explanation}"


def render_user_message(children: list[TreeNode]) -> str:
    """The numbered children with their verdicts, and the exact totals."""
    total = sum(c.normal_count + c.abnormal_count for c in children)
    abnormal = sum(c.abnormal_count for c in children)
    items = "\n".join(_describe(c).format(i=i) for i, c in enumerate(children, 1))
    return (
        f"Dataset: {children[0].dataset}. {len(children)} consecutive children, oldest first.\n"
        f"Totals: {total} log sequences, {abnormal} abnormal, {total - abnormal} normal.\n\n"
        f"{items}\n\n"
        "Judge the whole run and call `submit_verdict`."
    )


# Text hashed into cache keys: everything the model is shown.
CACHE_TEXT = SYSTEM_PROMPT + repr([OPEN_NODE_TOOL, SUBMIT_VERDICT_TOOL]) + NUDGE_NO_TOOL_CALL + NUDGE_LAST_ROUND
