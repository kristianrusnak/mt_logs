"""The judge agent.

v0 is a single-node LangGraph graph (prompt -> model -> Verdict). The Thought -> Action (tool
call) -> Observation loop, capped at `agent.max_steps`, extends this same graph with tool nodes;
`evaluate_window` stays the entry point.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from mt_agent.agent.prompts import get_prompt, resolve_version
from mt_agent.schemas.models import Verdict, Window

MAX_ATTEMPTS = 2  # first try + one retry when the model output does not validate


# Some models (seen with mimo-2.6-flash on `classify-v0.2`) write the label or the closing of the JSON object into the
# explanation text: "...sequence.\n"classification": normal}" or "...fault.\n"}".
_LABEL_ECHO = re.compile(r"\s*\{?\s*\"?classification\"?\s*:\s*\"?(?:normal|abnormal)\"?\s*\}?\s*$", re.IGNORECASE)
_JSON_TAIL = re.compile(r"\s*\n\s*\"?\}\s*$")


def clean_explanation(text: str) -> str:
    """The explanation without a label echo or stray JSON closing that the model appended to it."""
    return _JSON_TAIL.sub("", _LABEL_ECHO.sub("", text)).rstrip()


class VerdictParseError(RuntimeError):
    """The model did not produce a valid Verdict, even after the retry."""


class AgentState(TypedDict, total=False):
    window: Window
    verdict: Verdict


def build_graph(model, prompt_version: str):
    """Compile the agent graph around a chat model (anything with `with_structured_output`) and a prompt version."""
    prompt = get_prompt(prompt_version)
    schema = getattr(prompt, "OUTPUT_MODEL", Verdict)  # a version may ask for another field order
    structured = model.with_structured_output(schema)

    def to_verdict(result) -> Verdict:
        data = result.model_dump() if isinstance(result, BaseModel) else result
        verdict = Verdict.model_validate(schema.model_validate(data).model_dump())
        return verdict.model_copy(update={"explanation": clean_explanation(verdict.explanation)})

    def classify(state: AgentState) -> AgentState:
        messages = [SystemMessage(prompt.render_system_prompt(state["window"].dataset)), HumanMessage(prompt.render_user_message(state["window"]))]
        last_error: Exception | None = None
        for _ in range(MAX_ATTEMPTS):
            try:
                result = structured.invoke(messages)
                if isinstance(result, (BaseModel, dict)):
                    return {"verdict": to_verdict(result)}
                last_error = ValueError(f"unexpected model output: {result!r}")
            except (ValidationError, ValueError) as exc:
                last_error = exc
        raise VerdictParseError(f"no valid Verdict for window {state['window'].id}: {last_error}")

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", END)
    return graph.compile()


def make_evaluator(model, prompt_version: str) -> Callable[[Window], Verdict]:
    """One compiled graph for `model` and `prompt_version`, as a `window -> Verdict` function."""
    graph = build_graph(model, resolve_version(prompt_version))
    return lambda window: graph.invoke({"window": window})["verdict"]


_default_evaluators: dict[tuple[str, str], Callable[[Window], Verdict]] = {}


def evaluate_window(window: Window, model=None, prompt_version: str | None = None) -> Verdict:
    """Classify and explain one window. `model` overrides the configured agent model (tests);
    `prompt_version` overrides `agent.prompt_version` from the config."""
    from mt_agent.config import load_config

    config = load_config()
    version = resolve_version(prompt_version or config.agent.prompt_version)
    if model is not None:
        return make_evaluator(model, version)(window)
    key = (version, config.models.agent)
    if key not in _default_evaluators:
        from mt_agent.llm.factory import get_chat_model

        _default_evaluators[key] = make_evaluator(get_chat_model("agent", config), version)
    return _default_evaluators[key](window)
