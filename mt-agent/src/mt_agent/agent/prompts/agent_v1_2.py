"""FROZEN prompt `agent-v1.2`: `agent-v1.1` whose explanation is written only from what the judge can see.

Do not edit: changes go into a new `agent_v*.py` file and a new entry in `prompts/__init__.py`.

Same graph (`graph_v1`), task, dataset notes, user message, tool schemas and nudges as v1.1, and the same instruction to look the
sequence up whenever a line sounds alarming. What changes is how the explanation is written. The explanation judge (`eval.judge`,
the mt-dataset 5-criterion judge) sees the numbered log lines, the per-line tags and the label, and nothing else: not the dataset
notes in this prompt, not the `template_stats` result. On the v1.1 dev runs (docs/plan.md) the judge failed groundedness for every
explanation, and the failure reasons fall into six groups, each handled by one rule below:
  1. cites the lookup or the reference collection ("58 normal windows", "zero abnormal-side lines"): v1.0 and v1.1 tell the model to
     "cite reference statistics as such"; v1.2 says the opposite. 93 to 100% of mimo's v1.1 explanations did it (keyword check, `eval.accuracy`);
  2. cites the dataset notes ("the dataset flags re-replication", "designated routine in BGL");
  3. recites the usual order of events instead of the line order (25 of the 28 HDFS sequence-summary failures are about order or position,
     13 of them the same one: "allocation, then replication" while line 1 is a receive that comes before the allocation);
  4. adds detail no line carries (intervals, "many nodes", "scheduled", "coordinated", miscounted lines);
  5. names a mechanism no line names ("back-pressure", "DataBlockScanner", "dotted-zero format marks start-up dumps");
  6. folds neighbouring lines into the cause: the judge sees the tags and fails a cause that mixes a [normal] follow-up line (a read-only
     remount) into the [abnormal] driver.
The model still decides with everything it has (notes, lookup); only the explanation is restricted. Accuracy is expected to stay as in
v1.1 and is checked on dev before this version is trusted.
"""
from __future__ import annotations

from mt_agent.agent.prompts import agent_v1_0, agent_v1_1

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

# The v0.2 prompt up to its OUTPUT FORMAT section (through v1.0, whose assert pins it); v1.1 and v1.0 share it.
_TASK_AND_RULES = agent_v1_1._TASK_AND_RULES

# v1.1's TOOLS section up to the sentence that tells the model to cite reference statistics; that sentence is what v1.2 reverses.
_V1_1_TOOLS = agent_v1_1.TOOLS_AND_FINISHING.partition("## FINISHING")[0]
_TOOLS_USE_AND_WEIGHING = _V1_1_TOOLS.partition(" In the explanation, cite reference statistics as such")[0]
assert _TOOLS_USE_AND_WEIGHING.rstrip().endswith("The dataset notes above still decide what counts as a fault.")

TOOLS_AND_FINISHING = f"""\
{_TOOLS_USE_AND_WEIGHING} The notes and the lookup are for your decision only: they never appear in the explanation (see the next section).

## WRITING THE EXPLANATION
Decide with everything you have: the log lines, the dataset notes and the lookup. Then write the explanation for a reader who has only the numbered log lines and your classification. That reader cannot see these instructions, the dataset notes, the reference collection or the lookup result, and has no outside knowledge of the system. They check every statement against the lines and reject whatever they cannot find there. A verdict that rests on the notes or the lookup must still be put in terms of the lines themselves: what a line literally says and where it sits.
- Never mention the lookup, "reference" logs or windows, statistics, counts, rates or percentages taken from it, "the dataset", "the notes", how the dataset labels or treats an event, or what is "typical", "usual" or "known" for this system.
- Every claim must point to line numbers. Quote or closely paraphrase the line's own words. Name a component, user, node, error code or value only if it appears in the lines, copied exactly. Give how many lines match only if you counted them; otherwise cite the line numbers.
- Do not add meaning the lines do not state: no purpose or mechanism (such as "scheduled", "heartbeat", "retry", "back-pressure", "coordinated", "start-up dump"), no cause and effect between lines unless a line says so, no timing, interval or periodicity that you worked out yourself, and no claim that something "completed", "recovered" or "ended correctly" unless a line says so.
- Sentence 1 (cause): name only the event or events that decide the verdict, by the line's own wording and number. Do not fold neighbouring or follow-up lines into the cause, and do not call any other line an error or a fault; they are background.
- Sentence 2 (summary): describe the order exactly as the line numbers show it, including how the window starts and ends (it is a cut-out and may begin or end in the middle of a flow). Do not recite the usual lifecycle or order of events from the notes, and do not say "each", "all", "every" or "always" unless it holds for every line.
- Sentence 3 (contrast): rule out the opposite verdict with something visible in the lines. For a normal verdict, say what the alarming-sounding lines literally say (for example that an error "was detected and corrected") or that no line reports a failure; for an abnormal verdict, say what the cited lines report. Never argue from the lookup, the dataset notes or "this is how these logs usually look".
- Fewer, safer specifics beat many: a short claim with line numbers cannot be wrong in the ways a detailed one can.

## FINISHING
Before you submit, read the explanation sentence by sentence and ask of each claim: can the reader find this in the numbered lines? Delete or reword anything that rests on the notes, the lookup, your own interpretation or an unchecked count. Then call `{SUBMIT_VERDICT}` exactly once, with the explanation first and the classification it states, following the rules above. Do not write the answer as plain text, and do not call other tools in the same turn.
"""

SYSTEM_PROMPT = _TASK_AND_RULES + TOOLS_AND_FINISHING


def render_system_prompt(dataset: str) -> str:
    """Task and rules, the dataset's notes (if any), then the tools, writing and finishing sections."""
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
