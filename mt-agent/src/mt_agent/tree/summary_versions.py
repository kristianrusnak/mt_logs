"""Summarizer prompt versions. Each is a frozen module; `tree.summarizer_version` in the config (or `--summarizer-version`) picks one.

Add a version by creating `summary_prompt_v<N>.py` (never edit an old one) and registering it here. Unlike the agent prompts there is
no `default` alias yet: the config names the version, and moves to a newer one only when a run shows it is better.
"""
from __future__ import annotations

from types import ModuleType

from mt_agent.tree import summary_prompt, summary_prompt_v1_1

PROMPTS: dict[str, ModuleType] = {
    summary_prompt.VERSION: summary_prompt,  # the first real run (BGL scale run) is on this one
    summary_prompt_v1_1.VERSION: summary_prompt_v1_1,  # candidate: exact proportions, shorter, no "all N sequences" overclaims
}

DEFAULT_VERSION = summary_prompt.VERSION


def get_summary_prompt(version: str) -> ModuleType:
    """The prompt module for `version`: it has `VERSION`, `SYSTEM_PROMPT`, `render_user_message`, the tool dicts and `OUTPUT_MODEL`."""
    try:
        return PROMPTS[version]
    except KeyError:
        raise ValueError(f"unknown summarizer version {version!r}; available: {sorted(PROMPTS)}") from None
