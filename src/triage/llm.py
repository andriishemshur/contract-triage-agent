"""The only place where the chat model is created. Tests replace get_model()."""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

DEFAULT_MODEL = "claude-haiku-5-5"  # the model the evals were run on


@lru_cache(maxsize=1)
def get_model() -> ChatAnthropic:
    load_dotenv()  # reads ANTHROPIC_API_KEY from .env if present
    if not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ.pop("ANTHROPIC_API_KEY", None)  # empty, as in .env.example: treat it as not set
    # No temperature: current Claude models reject sampling params.
    return ChatAnthropic(model=os.environ.get("TRIAGE_MODEL", DEFAULT_MODEL), max_tokens=4096)
