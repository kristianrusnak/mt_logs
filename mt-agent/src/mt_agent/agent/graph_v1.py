"""The judge agent, v1: a tool-calling loop. `graph.py` (v0, single call) stays as it is and runs the `classify-v*` versions.

    START -> agent -> END
              |  ^
              v  |
              tools

`agent` is one LLM call with the tools bound. It either calls `template_stats` (the graph runs it in `tools`, appends the
result as the observation and returns to `agent`) or calls `submit_verdict`, whose arguments are the Verdict (the graph
ends). The loop is capped at `agent.max_steps` tool rounds: after the last one only `submit_verdict` is offered.

What the model is shown (prompt, tool descriptions, nudges) lives in the prompt module (`prompts/agent_v1_0.py`); this
file only wires it up. Bad model output (a plain-text reply, malformed `submit_verdict` arguments, an unknown tool) goes
back to the model as a message and counts as a format error; `MAX_FORMAT_ERRORS` of them raise `VerdictParseError`, like v0.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError

from mt_agent.agent.graph import VerdictParseError, clean_explanation
from mt_agent.agent.prompts import get_prompt, resolve_version
from mt_agent.config import Config
from mt_agent.reference import ReferenceIndex
from mt_agent.schemas.models import Verdict, Window
from mt_agent.tools.template_stats import template_stats

MAX_FORMAT_ERRORS = 2  # like v0's first try + one retry: the second malformed turn raises


class TracedVerdict(Verdict):
    """A `Verdict` that also carries how the agent got there. `trace` is not part of the dumped verdict."""

    trace: dict = Field(default_factory=dict, exclude=True)


class AgentState(TypedDict, total=False):
    window: Window
    messages: Annotated[list[AnyMessage], add_messages]
    rounds: int  # tool rounds used
    format_errors: int
    last_round_nudged: bool
    verdict: Verdict


IndexLoader = Callable[[str], ReferenceIndex]


def index_loader(config: Config) -> IndexLoader:
    """Loads (and keeps) the reference index of a dataset, as built by `python -m mt_agent.reference.build`."""
    loaded: dict[str, ReferenceIndex] = {}

    def load(dataset: str) -> ReferenceIndex:
        if dataset not in loaded:
            loaded[dataset] = ReferenceIndex.load(config.reference.index_path(dataset))
        return loaded[dataset]

    return load


def recursion_limit(max_steps: int) -> int:
    """Supersteps the graph can need: an agent turn per tool round, the final one and each format error, plus the tool turns."""
    return 2 * max_steps + MAX_FORMAT_ERRORS + 3


def build_graph(model, prompt_version: str, max_steps: int, load_index: IndexLoader):
    """Compile the agent graph around a chat model (anything with `bind_tools`), a prompt version and the step cap."""
    prompt = get_prompt(prompt_version)
    schema = prompt.OUTPUT_MODEL
    required = ", ".join(f"`{name}`" for name in schema.model_fields)
    with_tools = model.bind_tools([prompt.TEMPLATE_STATS_TOOL, prompt.SUBMIT_VERDICT_TOOL])
    submit_only = model.bind_tools([prompt.SUBMIT_VERDICT_TOOL])

    def to_verdict(args: dict) -> Verdict:
        verdict = Verdict.model_validate(schema.model_validate(args).model_dump())
        return verdict.model_copy(update={"explanation": clean_explanation(verdict.explanation)})

    def reject(calls: list[dict], reason: str) -> list[ToolMessage]:
        return [ToolMessage(reason, tool_call_id=c["id"], name=c["name"], status="error") for c in calls]

    def agent(state: AgentState) -> AgentState:
        messages = state["messages"]
        last_round = state.get("rounds", 0) >= max_steps
        new: list[AnyMessage] = []
        update: AgentState = {}
        if last_round and not state.get("last_round_nudged"):
            new.append(HumanMessage(prompt.NUDGE_LAST_ROUND))
            update["last_round_nudged"] = True
        response = (submit_only if last_round else with_tools).invoke([*messages, *new])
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
        elif last_round:  # only submit_verdict was offered
            error = f"called {[c['name'] for c in calls]} after the last tool round"
            new += [response, *reject(calls, f"No tool rounds left; call {prompt.SUBMIT_VERDICT}.")]
        else:
            return {**update, "messages": [*new, response]}  # tool calls: `tools` answers them

        failures = state.get("format_errors", 0) + 1
        if failures >= MAX_FORMAT_ERRORS:
            raise VerdictParseError(f"no valid Verdict for window {state['window'].id}: {error}")
        return {**update, "messages": new, "format_errors": failures}

    def run_tool(call: dict, window: Window) -> ToolMessage:
        if call["name"] != prompt.TEMPLATE_STATS:
            return ToolMessage(f"Unknown tool {call['name']!r}; available: {prompt.TEMPLATE_STATS}, {prompt.SUBMIT_VERDICT}.",
                               tool_call_id=call["id"], name=call["name"], status="error")
        try:
            args = prompt.TemplateStatsArgs.model_validate(call["args"])
            result = template_stats(window, load_index(window.dataset), args.lines or None)
        except ValueError as exc:  # bad arguments, line numbers out of range, a window without templates: the model can react
            return ToolMessage(f"error: {exc}", tool_call_id=call["id"], name=call["name"], status="error")
        return ToolMessage(json.dumps(result), tool_call_id=call["id"], name=call["name"])

    def tools(state: AgentState) -> AgentState:
        calls = state["messages"][-1].tool_calls
        return {"messages": [run_tool(c, state["window"]) for c in calls], "rounds": state.get("rounds", 0) + 1}

    def route(state: AgentState) -> str:
        if "verdict" in state:
            return END
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "agent": "agent", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def trace_of(state: AgentState, submit_name: str) -> dict:
    """What the agent did, for the eval rows: tool calls with their arguments and whether they errored, and the loop counters."""
    messages = state["messages"]
    errored = {m.tool_call_id for m in messages if isinstance(m, ToolMessage) and m.status == "error"}
    calls = [
        {"name": c["name"], "args": c["args"], **({"error": True} if c["id"] in errored else {})}
        for m in messages
        if isinstance(m, AIMessage)
        for c in m.tool_calls
        if c["name"] != submit_name
    ]
    return {
        "tool_rounds": state.get("rounds", 0),
        "tool_calls": calls,
        "format_errors": state.get("format_errors", 0),
        "hit_step_cap": bool(state.get("last_round_nudged")),
    }


def make_evaluator(model, prompt_version: str, config: Config | None = None, load_index: IndexLoader | None = None) -> Callable[[Window], Verdict]:
    """One compiled graph for `model` and `prompt_version`, as a `window -> Verdict` function.

    The returned verdict is a `TracedVerdict`; `config` gives `agent.max_steps` and the reference index location.
    """
    from mt_agent.config import load_config

    config = config or load_config()
    version = resolve_version(prompt_version)
    prompt = get_prompt(version)
    graph = build_graph(model, version, config.agent.max_steps, load_index or index_loader(config))
    limit = recursion_limit(config.agent.max_steps)

    def evaluate(window: Window) -> Verdict:
        start = {"window": window, "messages": [SystemMessage(prompt.render_system_prompt(window.dataset)), HumanMessage(prompt.render_user_message(window))]}
        state = graph.invoke(start, {"recursion_limit": limit})
        return TracedVerdict(**state["verdict"].model_dump(), trace=trace_of(state, prompt.SUBMIT_VERDICT))

    return evaluate
