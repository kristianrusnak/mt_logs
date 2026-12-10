"""Builds chat models per role (`agent`, `summarizer`) from config, via the LiteLLM proxy."""
from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv

from mt_agent.config import Config, load_config

Role = Literal["agent", "summarizer"]

PROXY_PREFIX = "litellm_proxy/"


def proxy_model_name(model: str) -> str:
    """Route `model` through the LiteLLM proxy instead of a direct provider.

    Config names are proxy routes (`azure/gpt-6-luna`, `mimo-2.6-flash`). Without the prefix
    LiteLLM reads `azure/` as the Azure provider and calls Azure directly with `gpt-6-luna`,
    while a bare name has no provider at all; both bypass `LITELLM_API_BASE`.
    """
    return model if model.startswith(PROXY_PREFIX) else f"{PROXY_PREFIX}{model}"


def get_chat_model(role: Role, config: Config | None = None):
    """Return a LangChain chat model (langchain-litellm) for the role's configured model name.

    Temperature and reasoning effort come from `llm:` in the config. If the model rejects them
    (some reasoning models only accept their default temperature), LiteLLM drops them instead
    of failing, so the call still goes through.
    """
    from langchain_litellm import ChatLiteLLM

    load_dotenv()
    config = config or load_config()
    model_kwargs: dict = {"drop_params": True}
    if config.llm.reasoning_effort:
        model_kwargs["reasoning_effort"] = config.llm.reasoning_effort
    return ChatLiteLLM(
        model=proxy_model_name(getattr(config.models, role)),
        api_base=os.environ.get("LITELLM_API_BASE"),
        api_key=os.environ.get("LITELLM_API_KEY"),
        temperature=config.llm.temperature,
        model_kwargs=model_kwargs,
    )
