"""LLM access. Returns None when no LLM is configured so the app falls back to extractive answers."""
from __future__ import annotations

import logging
import os

from .config import Settings, get_settings

log = logging.getLogger(__name__)


class AnthropicLLM:
    def __init__(self, model: str, max_tokens: int):
        import anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, system: str, user: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()


class OpenAICompatibleLLM:
    """Any OpenAI-compatible chat API: Google Gemini, Groq, OpenRouter, a local Ollama server, OpenAI itself."""

    def __init__(self, model: str, max_tokens: int, base_url: str, api_key: str):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url or None, api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, system: str, user: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return (response.choices[0].message.content or "").strip()


def get_llm(settings: Settings | None = None):
    settings = settings or get_settings()
    if settings.llm_provider == "none":
        return None
    if settings.llm_provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            log.warning("ANTHROPIC_API_KEY is not set - falling back to extractive answers (no LLM).")
            return None
        return AnthropicLLM(settings.llm_model, settings.llm_max_tokens)
    if settings.llm_provider == "openai":
        if settings.llm_model.startswith("claude"):
            raise ValueError("LLM_PROVIDER=openai needs LLM_MODEL set to a model name from that provider (see .env.example).")
        api_key = os.getenv("LLM_API_KEY") or ("ollama" if "localhost" in settings.llm_base_url else "")
        if not api_key:
            log.warning("LLM_API_KEY is not set - falling back to extractive answers (no LLM).")
            return None
        return OpenAICompatibleLLM(settings.llm_model, settings.llm_max_tokens, settings.llm_base_url, api_key)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")
