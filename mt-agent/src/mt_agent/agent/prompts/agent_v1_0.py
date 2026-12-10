"""FROZEN prompt and tool texts of `agent-v1.0`: the `classify-v0.2` judge with a tool-calling loop (graph `graph_v1`).

Do not edit: changes go into a new `agent_v*.py` file and a new entry in `prompts/__init__.py`.

Same task, dataset notes and user message as `classify-v0.2`, so the comparison with it isolates what the tools add.
Differences from v0.2:
- the model may call `template_stats` (reference counts for the templates of the window being judged) before it answers;
- the answer is not a structured-output reply but a call of `submit_verdict`, whose arguments are `ReasonedVerdict`
  (explanation first, as in v0.2); a plain-text reply is not accepted;
- v0.2's `## OUTPUT FORMAT` section is replaced by `## TOOLS` and `## FINISHING`.

Everything the model sees is defined here (tool descriptions, argument schemas, the two nudge messages); `graph_v1` only
wires it up.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from mt_agent.agent.prompts import classify_v0_1, classify_v0_2
from mt_agent.schemas.models import ReasonedVerdict

GRAPH = "v1"  # which graph module runs this prompt (see `mt_agent.agent.versions`); prompts without it run on `graph`
OUTPUT_MODEL = ReasonedVerdict

TEMPLATE_STATS = "template_stats"
SUBMIT_VERDICT = "submit_verdict"


class TemplateStatsArgs(BaseModel):
    lines: list[int] | None = Field(
        None,
        description="1-based line numbers, as numbered in the sequence, whose templates to look up. Omit to look up every distinct template of the sequence.",
    )


TEMPLATE_STATS_DESCRIPTION = """\
Compare this sequence with a labelled reference collection of normal and abnormal sequences from the same system. Returns one entry per distinct log template of the sequence (or only those on the lines you ask for): `lines` it occupies, `count` in this sequence, `seen_in_reference`, and for each label (`normal`, `abnormal`) the reference `lines` and `windows` counts, `line_rate` and `window_rate` (shares of that label's own total, so comparable across labels) and `windows_with_count_ge` (of that label's reference windows containing the template, the share with at least this many occurrences). `reference` gives each label's totals. The rates are shares within each label, not the probability that a sequence is abnormal. For HDFS only whole blocks are labelled, so an abnormal-side count means "occurs in an abnormal block", not "is the faulty line"."""

SUBMIT_VERDICT_DESCRIPTION = "Give the final answer: the explanation (written first) and the classification it states. Call this exactly once, when you are done; it ends the analysis."

# The v0.2 prompt up to its OUTPUT FORMAT section; v0.2 is frozen, so slicing it is safe.
_TASK_AND_RULES = classify_v0_2.SYSTEM_PROMPT.partition("## OUTPUT FORMAT")[0]
assert _TASK_AND_RULES.rstrip().endswith("never a placeholder, an ellipsis or a cut-off sentence.")

TOOLS_AND_FINISHING = f"""\
## TOOLS
You can call `{TEMPLATE_STATS}` to see how common the templates of this sequence are in labelled normal and abnormal reference logs. Use it when the wording alone does not settle whether a line is routine background or a genuine fault: an error-looking line you cannot place, or a terse line that might be a fault. Skip it when the sequence is plainly routine or plainly faulty. Your number of tool rounds is limited, so ask for what you need in as few calls as possible, preferably one call covering all lines you care about.
The reference counts are supporting evidence, not a verdict: a template that is common in normal reference logs and absent from abnormal ones points to routine behaviour, the opposite points to a fault, and a template the reference never saw says little by itself. The dataset notes above still decide what counts as a fault. In the explanation, cite reference statistics as such (for example "rare in the normal reference logs"); every claim about the sequence itself must still be traceable to a line of it.

## FINISHING
When you have decided, call `{SUBMIT_VERDICT}` exactly once, with the explanation first and the classification it states, following the rules above. Do not write the answer as plain text, and do not call other tools in the same turn.
"""

SYSTEM_PROMPT = _TASK_AND_RULES + TOOLS_AND_FINISHING

DATASET_NOTES = classify_v0_1.DATASET_NOTES

# Added by the graph, not by the model.
NUDGE_NO_TOOL_CALL = f"You did not call a tool. Give your answer by calling `{SUBMIT_VERDICT}`, or call `{TEMPLATE_STATS}` first if you need more evidence."
NUDGE_LAST_ROUND = f"You have used all your tool rounds. Give your final answer now by calling `{SUBMIT_VERDICT}`."


def _function_tool(name: str, description: str, parameters: type[BaseModel]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters.model_json_schema()}}


TEMPLATE_STATS_TOOL = _function_tool(TEMPLATE_STATS, TEMPLATE_STATS_DESCRIPTION, TemplateStatsArgs)
SUBMIT_VERDICT_TOOL = _function_tool(SUBMIT_VERDICT, SUBMIT_VERDICT_DESCRIPTION, OUTPUT_MODEL)


def render_system_prompt(dataset: str) -> str:
    """Task and rules, the dataset's notes (if any), then the tools and finishing sections."""
    note = DATASET_NOTES.get(dataset)
    return f"{_TASK_AND_RULES}{note}\n\n{TOOLS_AND_FINISHING}" if note else SYSTEM_PROMPT


render_user_message = classify_v0_1.render_user_message

# Text hashed into the eval cache key: everything the model is shown.
CACHE_TEXT = (
    SYSTEM_PROMPT
    + repr(sorted(DATASET_NOTES.items()))
    + repr([TEMPLATE_STATS_TOOL, SUBMIT_VERDICT_TOOL])
    + NUDGE_NO_TOOL_CALL
    + NUDGE_LAST_ROUND
)
