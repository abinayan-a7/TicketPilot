"""All provider-specific code lives here, and only here.

Uses the `openai` SDK pointed at an OpenAI-compatible endpoint (Gemini by default;
Groq and others work the same way). Configuration comes from environment variables.
To switch providers, change .env. To use a native SDK instead, rewrite only this
file and keep the same `chat()` contract.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable

from openai import OpenAI, RateLimitError


class LLMConfigError(RuntimeError):
    """Raised when required settings are missing from the environment / .env."""


class OpenAICompatLLM:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        raw_hook: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.model = model or os.getenv("LLM_MODEL")
        env_temp = os.getenv("LLM_TEMPERATURE")
        self.temperature = temperature if temperature is not None else (float(env_temp) if env_temp else None)

        missing = [
            name
            for name, value in (("LLM_API_KEY", self.api_key), ("LLM_BASE_URL", self.base_url), ("LLM_MODEL", self.model))
            if not value
        ]
        if missing:
            raise LLMConfigError(f"Missing {', '.join(missing)}. Copy .env.example to .env and fill it in.")

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.raw_hook = raw_hook  # optional callback that receives every raw response (for --raw)
        self.max_retries = 4

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """Send the conversation + tool list; return ONE assistant message as a plain dict.

        Returned shape (OpenAI format), `tool_calls` only present if the model wants tools:
            {"role": "assistant", "content": "...",
             "tool_calls": [{"id": "...", "type": "function",
                             "function": {"name": "...", "arguments": "<JSON string>"}}]}
        """
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        resp = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except RateLimitError:
                if attempt == self.max_retries:
                    raise
                wait_s = 12 * (attempt + 1)
                print(
                    f"  [rate limit 429; waiting {wait_s}s before retry {attempt + 1}/{self.max_retries}...]",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_s)
        assert resp is not None
        raw = resp.model_dump(exclude_none=True)
        if self.raw_hook:
            self.raw_hook(raw)

        msg = raw["choices"][0]["message"]
        out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            calls = []
            for i, tc in enumerate(msg["tool_calls"]):
                # Copy the whole dict instead of rebuilding it: some providers attach extra fields
                # (e.g. Gemini "thought signatures") that must be sent back unchanged next round.
                tc = dict(tc)
                tc["id"] = tc.get("id") or f"call_{i}"
                tc["type"] = "function"
                tc["function"] = {**tc["function"], "arguments": tc["function"].get("arguments") or "{}"}
                calls.append(tc)
            out["tool_calls"] = calls
        return out


DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


class OpenAICompatEmbedder:
    """Embedding client sharing the same OpenAI-compatible provider config as OpenAICompatLLM."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
    ):
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.model = model or os.getenv("LLM_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        env_dims = os.getenv("LLM_EMBEDDING_DIMENSIONS")
        self.dimensions = dimensions if dimensions is not None else (int(env_dims) if env_dims else None)

        missing = [
            name
            for name, value in (("LLM_API_KEY", self.api_key), ("LLM_BASE_URL", self.base_url))
            if not value
        ]
        if missing:
            raise LLMConfigError(f"Missing {', '.join(missing)}. Copy .env.example to .env and fill it in.")

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.max_retries = 4

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string in the same order."""
        if not texts:
            return []

        kwargs: dict[str, Any] = {"model": self.model, "input": texts}
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions

        resp = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.embeddings.create(**kwargs)
                break
            except RateLimitError:
                if attempt == self.max_retries:
                    raise
                wait_s = 12 * (attempt + 1)
                print(
                    f"  [embedding rate limit 429; waiting {wait_s}s before retry {attempt + 1}/{self.max_retries}...]",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_s)
        assert resp is not None
        ordered = (
            sorted(resp.data, key=lambda item: item.index)
            if all(item.index is not None for item in resp.data)
            else list(resp.data)
        )
        return [list(item.embedding) for item in ordered]
