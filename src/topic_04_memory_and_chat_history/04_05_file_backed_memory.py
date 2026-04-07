from __future__ import annotations

from pathlib import Path
import json
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from common.models import get_chat_model


MEMORY_FILE = Path(__file__).resolve().parents[2] / "data" / "memory_chat.json"


def load_history() -> list:
    if not MEMORY_FILE.exists():
        return []
    return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))


def save_history(items: list) -> None:
    MEMORY_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def to_messages(history_items: list):
    messages = []
    for item in history_items:
        if item["role"] == "human":
            messages.append(HumanMessage(content=item["content"]))
        elif item["role"] == "ai":
            messages.append(AIMessage(content=item["content"]))
    return messages


if __name__ == "__main__":
    llm = get_chat_model()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Use persistent history from previous runs when useful."),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ]
    )
    chain = prompt | llm

    history_items = load_history()
    history_messages = to_messages(history_items)

    user_input = "I am revising LangChain memory. Suggest one next step based on my history."
    response = chain.invoke({"history": history_messages, "input": user_input})

    print(response.content)

    history_items.append({"role": "human", "content": user_input})
    history_items.append({"role": "ai", "content": response.content})
    save_history(history_items)

    print(f"Saved history turns to: {MEMORY_FILE}")
