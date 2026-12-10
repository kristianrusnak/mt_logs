"""Picks the graph that runs a version: `graph.py` (v0, single call) or `graph_v1.py` (tool loop).

A prompt module says which one with `GRAPH` (absent = v0). Use these entry points instead of `graph.evaluate_window`
/ `graph.make_evaluator`, which only know the v0 graph.
"""
from __future__ import annotations

from collections.abc import Callable

from mt_agent.agent.prompts import get_prompt, resolve_version
from mt_agent.config import Config
from mt_agent.schemas.models import Verdict, Window


def graph_of(version: str) -> str:
    """`"v0"` or `"v1"`: the graph that runs `version`."""
    return getattr(get_prompt(version), "GRAPH", "v0")


def make_evaluator(model, prompt_version: str, config: Config | None = None) -> Callable[[Window], Verdict]:
    """One compiled graph for `model` and `prompt_version`, as a `window -> Verdict` function."""
    version = resolve_version(prompt_version)
    if graph_of(version) == "v1":
        from mt_agent.agent import graph_v1

        return graph_v1.make_evaluator(model, version, config)
    from mt_agent.agent import graph

    return graph.make_evaluator(model, version)


_default_evaluators: dict[tuple[str, str], Callable[[Window], Verdict]] = {}


def evaluate_window(window: Window, model=None, prompt_version: str | None = None) -> Verdict:
    """Classify and explain one window. `model` overrides the configured agent model (tests);
    `prompt_version` overrides `agent.prompt_version` from the config."""
    from mt_agent.config import load_config

    config = load_config()
    version = resolve_version(prompt_version or config.agent.prompt_version)
    if model is not None:
        return make_evaluator(model, version, config)(window)
    key = (version, config.models.agent)
    if key not in _default_evaluators:
        from mt_agent.llm.factory import get_chat_model

        _default_evaluators[key] = make_evaluator(get_chat_model("agent", config), version, config)
    return _default_evaluators[key](window)
