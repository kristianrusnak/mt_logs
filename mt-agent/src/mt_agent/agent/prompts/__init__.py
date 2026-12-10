"""Prompt versions. Each version is a frozen module; `agent.prompt_version` in the config picks one.

`default` is an alias for the newest version (`DEFAULT_VERSION`); every other registered version is legacy
and stays runnable for comparison.

A prompt module with `GRAPH = "v1"` runs on `graph_v1.py` (the tool loop); the others run on `graph.py` (single call).
`mt_agent.agent.versions` picks the graph.

Add a version by creating `classify_v<N>.py` (never edit an old one), registering it here and moving
`DEFAULT_VERSION` to it. The previous default becomes legacy under its own name.
"""
from __future__ import annotations

from types import ModuleType

from mt_agent.agent.prompts import agent_v1_0, agent_v1_1, agent_v1_2, classify_v0, classify_v0_1, classify_v0_2

PROMPTS: dict[str, ModuleType] = {
    "classify-v0": classify_v0,
    "classify-v0.1": classify_v0_1,
    "classify-v0.2": classify_v0_2,  # explanation before classification; no contradictions at full dev size
    "agent-v1.0": agent_v1_0,  # candidate: v0.2 plus a tool-calling loop (`graph_v1`); not the default until its eval is in
    "agent-v1.1": agent_v1_1,  # candidate: v1.0 with a prompt that asks for the tool whenever a line sounds alarming
    "agent-v1.2": agent_v1_2,  # candidate: v1.1 whose explanation may only rest on what the judge sees (the log lines)
}

DEFAULT_ALIAS = "default"
DEFAULT_VERSION = "classify-v0.2"  # what `default` resolves to: the newest version
CANDIDATE_VERSIONS = ["agent-v1.0", "agent-v1.1", "agent-v1.2"]  # newer than the default but not evaluated yet; `DEFAULT_VERSION` moves to one when its eval is in
LEGACY_VERSIONS = sorted(v for v in PROMPTS if v != DEFAULT_VERSION and v not in CANDIDATE_VERSIONS)


def resolve_version(version: str) -> str:
    """The concrete version name for `version`, which may be the `default` alias."""
    version = DEFAULT_VERSION if version == DEFAULT_ALIAS else version
    if version not in PROMPTS:
        raise ValueError(f"unknown prompt_version {version!r}; available: {DEFAULT_ALIAS!r} (= {DEFAULT_VERSION}), candidate {CANDIDATE_VERSIONS}, legacy {LEGACY_VERSIONS}")
    return version


def get_prompt(version: str) -> ModuleType:
    """The prompt module for `version`; it has `render_system_prompt`, `render_user_message`, `CACHE_TEXT`."""
    return PROMPTS[resolve_version(version)]
