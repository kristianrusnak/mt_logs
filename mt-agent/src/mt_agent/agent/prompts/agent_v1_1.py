"""FROZEN prompt `agent-v1.1`: `agent-v1.0` with a TOOLS section that makes the model consult `template_stats` far more often.

Do not edit: changes go into a new `agent_v*.py` file and a new entry in `prompts/__init__.py`.

Same graph (`graph_v1`), task, rules, dataset notes, user message, tool schemas and nudges as v1.0; only the `## TOOLS` section differs.
Why: in the v1.0 dev runs (docs/plan.md) the model called the tool on 19 to 23% of the windows on BGL and Thunderbird and on 5% on HDFS, and
nearly always on windows that really are normal. Where it called the tool, v1.0 was right 13 of 13 (BGL, n=300) and 65 of 65
(Thunderbird, full dev) times that v0.2 was wrong; where it did not, it answered exactly like v0.2. 8 of the 9 remaining BGL false
positives never called the tool: v1.0 says "use it when the wording alone does not settle it" and "skip it when plainly routine or plainly
faulty", and the model skips it exactly when it is confidently wrong. v1.1 asks for a lookup whenever any line sounds alarming, in a single
call for all lines, and says how to weigh the result on HDFS, where the abnormal-side counts are labelled per block only.
"""
from __future__ import annotations

from mt_agent.agent.prompts import agent_v1_0, classify_v0_2

GRAPH = agent_v1_0.GRAPH
OUTPUT_MODEL = agent_v1_0.OUTPUT_MODEL

TEMPLATE_STATS = agent_v1_0.TEMPLATE_STATS
SUBMIT_VERDICT = agent_v1_0.SUBMIT_VERDICT
TemplateStatsArgs = agent_v1_0.TemplateStatsArgs
TEMPLATE_STATS_DESCRIPTION = agent_v1_0.TEMPLATE_STATS_DESCRIPTION
SUBMIT_VERDICT_DESCRIPTION = agent_v1_0.SUBMIT_VERDICT_DESCRIPTION
TEMPLATE_STATS_TOOL = agent_v1_0.TEMPLATE_STATS_TOOL
SUBMIT_VERDICT_TOOL = agent_v1_0.SUBMIT_VERDICT_TOOL
NUDGE_NO_TOOL_CALL = agent_v1_0.NUDGE_NO_TOOL_CALL
NUDGE_LAST_ROUND = agent_v1_0.NUDGE_LAST_ROUND
DATASET_NOTES = agent_v1_0.DATASET_NOTES

# The v0.2 prompt up to its OUTPUT FORMAT section; v0.2 is frozen, so slicing it is safe.
_TASK_AND_RULES = classify_v0_2.SYSTEM_PROMPT.partition("## OUTPUT FORMAT")[0]
assert _TASK_AND_RULES == agent_v1_0._TASK_AND_RULES

TOOLS_AND_FINISHING = f"""\
## TOOLS
You can call `{TEMPLATE_STATS}` to see how common the templates of this sequence are in labelled normal and abnormal reference logs. In these datasets the wording of a line is an unreliable guide: many lines that sound alarming are routine background, and some terse lines are genuine faults. So check before you decide:
- Call `{TEMPLATE_STATS}` whenever any line contains alarming wording (for example error, fatal, fail, fault, panic, exception, timeout, refused, unable, out of memory, segfault, "shutdown failed") or you cannot confidently place a line as routine. Do this even when you already lean towards a verdict.
- Make one call for the whole sequence (leave `lines` out) rather than several calls for single lines; your number of tool rounds is limited.
- Skip it only when every line of the sequence is plainly routine and none of them has alarming wording.

How to weigh the result: the reference counts are supporting evidence, not a verdict. A template that is common in normal reference logs and absent from or rare in abnormal ones is routine background, however alarming its wording sounds. A template that is common in abnormal reference logs and rare in normal ones is a candidate for the fault. A template the reference never saw says little by itself. On HDFS only whole blocks are labelled, so an abnormal-side count there only says that the template occurs in abnormal blocks (abnormal blocks contain the same routine lifecycle lines as normal ones): rely on the dataset notes and the lifecycle of the block first. The dataset notes above still decide what counts as a fault. In the explanation, cite reference statistics as such (for example "rare in the normal reference logs"); every claim about the sequence itself must still be traceable to a line of it.

## FINISHING
When you have decided, call `{SUBMIT_VERDICT}` exactly once, with the explanation first and the classification it states, following the rules above. Do not write the answer as plain text, and do not call other tools in the same turn.
"""

SYSTEM_PROMPT = _TASK_AND_RULES + TOOLS_AND_FINISHING


def render_system_prompt(dataset: str) -> str:
    """Task and rules, the dataset's notes (if any), then the tools and finishing sections."""
    note = DATASET_NOTES.get(dataset)
    return f"{_TASK_AND_RULES}{note}\n\n{TOOLS_AND_FINISHING}" if note else SYSTEM_PROMPT


render_user_message = agent_v1_0.render_user_message

# Text hashed into the eval cache key: everything the model is shown.
CACHE_TEXT = (
    SYSTEM_PROMPT
    + repr(sorted(DATASET_NOTES.items()))
    + repr([TEMPLATE_STATS_TOOL, SUBMIT_VERDICT_TOOL])
    + NUDGE_NO_TOOL_CALL
    + NUDGE_LAST_ROUND
)
