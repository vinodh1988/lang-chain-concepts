from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import load_environment
from common.models import get_chat_model


if __name__ == "__main__":
    load_environment()
    for provider in ("openai", "gemini"):
        try:
            llm = get_chat_model(provider=provider)
            print(f"[OK] {provider} configured with model: {llm.__class__.__name__}")
        except Exception as exc:
            print(f"[WARN] {provider} not ready: {exc}")
