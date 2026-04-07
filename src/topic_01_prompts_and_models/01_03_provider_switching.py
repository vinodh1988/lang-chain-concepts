from pathlib import Path
import os
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import load_environment
from common.models import get_chat_model


if __name__ == "__main__":
    load_environment()

    for provider in ("openai", "gemini"):
        try:
            llm = get_chat_model(provider=provider)
            response = llm.invoke("Reply with one sentence: what is LangChain?")
            print(f"\nProvider: {provider}")
            print(response.content)
        except Exception as exc:
            print(f"\nProvider: {provider}")
            print(f"Not available: {exc}")

    print(f"\nDefault provider from env: {os.getenv('DEFAULT_PROVIDER', 'openai')}")
