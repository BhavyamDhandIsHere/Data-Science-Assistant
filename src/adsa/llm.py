"""Optional LLM narrative enhancer (Gemini / OpenAI) with deterministic fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


def _load_dotenv_if_present() -> None:
    """
    Load key=value pairs from .env in current working directory or project root.

    This is a lightweight dotenv loader that avoids adding an external dependency.
    It checks two locations for .env files (in that order) and loads the first one found.
    Duplicate keys across files are handled by using the first value seen.

    Search Order:
        1. Current working directory (Path.cwd() / ".env")
        2. Project root (two directories up from this module)

    Parsing Rules:
        - Empty lines are ignored
        - Lines starting with "#" are treated as comments
        - Values may be optionally quoted with single or double quotes
        - Only keys not already in os.environ are loaded (prevents overwriting)

    Note: This is an internal helper function. For external use, prefer LLMConfig.from_env()
    which calls this function and constructs the full configuration.
    """
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    seen: set[Path] = set()
    for env_path in candidates:
        resolved = env_path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        for raw_line in resolved.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


@dataclass
class LLMConfig:
    """
    Runtime configuration for optional LLM narrative enhancement.

    This dataclass holds the provider and credentials needed to call external
    LLM APIs (Gemini or OpenAI). If not configured or credentials missing,
    the system gracefully degrades to deterministic fallbacks.

    Attributes:
        provider: The LLM provider to use. One of "none" (disabled), "gemini", or "openai".
            Defaults to "gemini" for convenience but will fall back if not configured.
        api_key: The API key for the chosen provider. If None, the provider is disabled.
        model: The specific model name to use. Defaults vary by provider:
            - Gemini: "gemini-2.5-flash"
            - OpenAI: "gpt-4o-mini"

    Class Methods:
        from_env(): Creates LLMConfig by reading environment variables or .env file.

    Properties:
        is_enabled: Returns True if provider is configured with a valid API key.
    """

    provider: Literal["none", "gemini", "openai"] = "gemini"
    api_key: str | None = None
    model: str | None = None

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """
        Create LLMConfig by loading credentials from environment or .env file.

        Loads .env from current working directory or project root if present.
        Checks for GEMINI_API_KEY first, then OPENAI_API_KEY. Falls back to
        "none" if no API keys are found.

        Environment Variables:
            GEMINI_API_KEY: API key for Google Gemini (tested first).
            ADSA_GEMINI_MODEL: Optional model override (default: gemini-2.5-flash).
            OPENAI_API_KEY: API key for OpenAI (checked if no Gemini key).
            ADSA_OPENAI_MODEL: Optional model override (default: gpt-4o-mini).

        Returns:
            LLMConfig populated with the first available provider and credentials,
            or a disabled config if no keys are found.
        """
        _load_dotenv_if_present()
        if os.getenv("GEMINI_API_KEY"):
            return cls(
                provider="gemini",
                api_key=os.getenv("GEMINI_API_KEY"),
                model=os.getenv("ADSA_GEMINI_MODEL", "gemini-2.5-flash"),
            )
        if os.getenv("OPENAI_API_KEY"):
            return cls(
                provider="openai",
                api_key=os.getenv("OPENAI_API_KEY"),
                model=os.getenv("ADSA_OPENAI_MODEL", "gpt-4o-mini"),
            )
        return cls(provider="none")

    @property
    def is_enabled(self) -> bool:
        """
        Check if the LLM provider is properly configured and enabled.

        Returns:
            True if provider is not "none" and api_key is non-empty,
            False otherwise.
        """
        return self.provider != "none" and bool(self.api_key)


def generate_llm_text(prompt: str, config: LLMConfig | None, max_tokens: int = 450) -> str | None:
    """
    Generate concise narrative text via Gemini or OpenAI, returning None on failure or disabled.

    This function provides optional LLM-enhanced narrative generation for reports.
    If no LLM is configured or an error occurs, it returns None to signal the
    caller to fall back to deterministic text generation.

    Args:
        prompt: The user prompt containing data summary and context for the LLM.
            Typically includes statistics, model performance metrics, and other
            relevant information needed for narrative generation.
        config: LLM configuration specifying provider and credentials. If None
            or disabled, returns None immediately.
        max_tokens: Maximum tokens for the LLM response. Default is 450 tokens.

    Returns:
        Generated text from the LLM, stripped of leading/trailing whitespace,
        or None if:
        - config is None or has is_enabled == False
        - API call fails (any exception)
        - Response body is empty

    Notes:
        - Uses temperature=0.2 for deterministic, consistent outputs.
        - OpenAI calls use a system prompt instructing the model to be a "concise
          senior data scientist" who sticks strictly to provided numbers and facts.
        - Graceful degradation: all failures return None, allowing callers to use
          deterministic fallback narrative.
    """
    if config is None or not config.is_enabled:
        return None

    try:
        if config.provider == "gemini":
            from google import genai  # type: ignore

            client = genai.Client(api_key=config.api_key)
            model_name = config.model or "gemini-2.5-flash"
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = getattr(resp, "text", None)
            return text.strip() if text else None

        if config.provider == "openai":
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=config.api_key)
            model_name = config.model or "gpt-4o-mini"
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a concise senior data scientist. Stick strictly to the numbers "
                            "and facts provided. Never invent metrics."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.2,
            )
            content = resp.choices[0].message.content
            return content.strip() if content else None
    except Exception:
        # Always degrade gracefully to deterministic narrative
        return None

    return None
