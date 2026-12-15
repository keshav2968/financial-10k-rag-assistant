"""Step 6: the answer generator. All providers go through LangChain chat models,
so swapping Ollama <-> Groq <-> OpenAI is a one-line config change.

Free options:
  ollama - runs a model on your own machine (https://ollama.com), no key, no cost
  groq   - hosted Llama models with a free API tier (https://console.groq.com)
  none   - retrieval only; the app shows the cited passages without an LLM answer
"""
from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

PROVIDERS = {
    "ollama": "llama3.2:3b",
    "groq": "llama-3.1-8b-instant",
    "openai": "gpt-4o-mini",
    "none": "",
}


def ollama_running(timeout: float = 0.5) -> bool:
    import requests

    try:
        return requests.get(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"), timeout=timeout).ok
    except requests.RequestException:
        return False


def default_provider() -> str:
    """LLM_PROVIDER if set; else whichever API key is set; else Ollama if it is
    running locally; else retrieval-only (e.g. on a hosted demo with no keys)."""
    if os.getenv("LLM_PROVIDER"):
        return os.environ["LLM_PROVIDER"].lower()
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "ollama" if ollama_running() else "none"


def get_chat_model(provider: str, model: str | None = None, temperature: float = 0.0) -> BaseChatModel | None:
    provider = provider.lower()
    model = model or os.getenv("LLM_MODEL") or PROVIDERS.get(provider, "")
    if provider == "none":
        return None
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, temperature=temperature,
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature)
    raise ValueError(f"unknown LLM provider {provider!r}; choose from {list(PROVIDERS)}")
