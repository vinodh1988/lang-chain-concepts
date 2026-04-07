from __future__ import annotations

import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from .config import load_environment, require_env


def get_chat_model(provider: str | None = None, temperature: float = 0.2):
    load_environment()
    selected = (provider or os.getenv("DEFAULT_PROVIDER", "openai")).strip().lower()

    if selected == "openai":
        require_env("OPENAI_API_KEY")
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=model_name, temperature=temperature)

    if selected == "gemini":
        require_env("GOOGLE_API_KEY")
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)

    raise ValueError("Unknown provider. Use 'openai' or 'gemini'.")
