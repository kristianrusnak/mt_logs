"""The summarizer: a separate agent that turns the verdicts of a group of children into the parent's verdict.

    START -> agent -> END
              |  ^
              v  |
              tools

Same shape as the judge loop in `agent/graph_v1.py`: `agent` is one LLM call with `open_node` and `submit_verdict` bound; an
`open_node` call is run in `tools` and answered, `submit_verdict` ends the graph with the Verdict. At most `agent.max_steps`
tool rounds, then only `submit_verdict` is offered. Bad output goes back to the model as a message and counts as a format error;
`MAX_FORMAT_ERRORS` of them raise `VerdictParseError`.

The prompt and tool texts live in `tree/summary_prompt.py`.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from types import ModuleType
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from mt_agent.agent.graph import VerdictParseError, clean_explanation
from mt_agent.agent.graph_v1 import MAX_FORMAT_ERRORS, recursion_limit
from mt_agent.config import Config
from mt_agent.schemas.models import TreeNode, Verdict
from mt_agent.store.base import Store
from mt_agent.tools.open_node import open_node
from mt_agent.tree import summary_prompt
from mt_agent.tree.summary_versions import get_summary_prompt
from mt_agent.tree.builder import Summarizer


class SummarizerState(TypedDict, total=False):
    children: list[TreeNode]
    messages: Annotated[list[AnyMessage], add_messages]
    rounds: int
    format_errors: int
    last_round_nudged: bool
    verdict: Verdict


def build_graph(model, store: Store, max_steps: int, prompt: ModuleType = summary_prompt):
    """Compile the summarizer graph around a chat model (anything with `bind_tools`) and the store `open_node` reads from.

    `prompt` is the prompt module of one summarizer version (`tree/summary_versions.py`); the default is `summary-v1.0`."""
    with_tools = model.bind_tools([prompt.OPEN_NODE_TOOL, prompt.SUBMIT_VERDICT_TOOL])
    submit_only = model.bind_tools([prompt.SUBMIT_VERDICT_TOOL])
    required = ", ".join(f"`{name}`" for name in prompt.OUTPUT_MODEL.model_fields)

    def to_verdict(args: dict) -> Verdict:
        verdict = Verdict.model_validate(prompt.OUTPUT_MODEL.model_validate(args).model_dump())
        return verdict.model_copy(update={"explanation": clean_explanation(verdict.explanation)})

    def reject(calls: list[dict], reason: str) -> list[ToolMessage]:
        return [ToolMessage(reason, tool_call_id=c["id"], name=c["name"], status="error") for c in calls]

    def agent(state: SummarizerState) -> SummarizerState:
        last_round = state.get("rounds", 0) >= max_steps
        new: list[AnyMessage] = []
        update: SummarizerState = {}
        if last_round and not state.get("last_round_nudged"):
            new.append(HumanMessage(prompt.NUDGE_LAST_ROUND))
            update["last_round_nudged"] = True
        response = (submit_only if last_round else with_tools).invoke([*state["messages"], *new])
        calls = response.tool_calls or []
        submit = next((c for c in calls if c["name"] == prompt.SUBMIT_VERDICT), None)

        error: str | None = None
        if submit is not None:  # wins over any other call in the same turn
            try:
                return {**update, "messages": [*new, response], "verdict": to_verdict(submit["args"])}
            except (ValidationError, ValueError) as exc:
                error = f"{prompt.SUBMIT_VERDICT} arguments are invalid: {exc}. Give every required field in one call: {required}."
                new += [response, *reject(calls, error)]
        elif not calls:
            error = "no tool call in the reply"
            new += [response, HumanMessage(prompt.NUDGE_NO_TOOL_CALL)]
        elif last_round:
            error = f"called {[c['name'] for c in calls]} after the last tool round"
            new += [response, *reject(calls, f"No tool rounds left; call {prompt.SUBMIT_VERDICT}.")]
        else:
            return {**update, "messages": [*new, response]}  # open_node calls: `tools` answers them

        failures = state.get("format_errors", 0) + 1
        if failures >= MAX_FORMAT_ERRORS:
            ids = ", ".join(c.id for c in state["children"])
            raise VerdictParseError(f"no valid Verdict for the group [{ids}]: {error}")
        return {**update, "messages": new, "format_errors": failures}

    def run_tool(call: dict) -> ToolMessage:
        if call["name"] != prompt.OPEN_NODE:
            return ToolMessage(f"Unknown tool {call['name']!r}; available: {prompt.OPEN_NODE}, {prompt.SUBMIT_VERDICT}.",
                               tool_call_id=call["id"], name=call["name"], status="error")
        try:
            args = prompt.OpenNodeArgs.model_validate(call["args"])
            result = open_node(store, args.node_id)
        except ValueError as exc:  # bad arguments, unknown node: the model can react
            return ToolMessage(f"error: {exc}", tool_call_id=call["id"], name=call["name"], status="error")
        return ToolMessage(json.dumps(result), tool_call_id=call["id"], name=call["name"])

    def tools(state: SummarizerState) -> SummarizerState:
        return {"messages": [run_tool(c) for c in state["messages"][-1].tool_calls], "rounds": state.get("rounds", 0) + 1}

    def route(state: SummarizerState) -> str:
        if "verdict" in state:
            return END
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "agent"

    graph = StateGraph(SummarizerState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "agent": "agent", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def make_summarizer(model, store: Store, config: Config | None = None) -> Summarizer:
    """One compiled graph for `model`, as a `children -> Verdict` function. `agent.max_steps` caps the `open_node` rounds.
    The prompt is the config's `tree.summarizer_version`."""
    from mt_agent.config import load_config

    config = config or load_config()
    prompt = get_summary_prompt(config.tree.summarizer_version)
    graph = build_graph(model, store, config.agent.max_steps, prompt)
    limit = recursion_limit(config.agent.max_steps)

    def summarize(children: list[TreeNode]) -> Verdict:
        start = {"children": children, "messages": [SystemMessage(prompt.SYSTEM_PROMPT), HumanMessage(prompt.render_user_message(children))]}
        return graph.invoke(start, {"recursion_limit": limit})["verdict"]

    return summarize
