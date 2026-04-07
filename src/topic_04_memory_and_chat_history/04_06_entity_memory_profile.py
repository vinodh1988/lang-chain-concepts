from pathlib import Path
import re
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from common.models import get_chat_model


profile_store: dict[str, dict[str, str]] = {}


def extract_profile_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}

    name_match = re.search(r"my name is ([A-Za-z]+)", text, re.IGNORECASE)
    if name_match:
        fields["name"] = name_match.group(1)

    language_match = re.search(r"i use ([A-Za-z+]+)", text, re.IGNORECASE)
    if language_match:
        fields["language"] = language_match.group(1)

    goal_match = re.search(r"my goal is ([^.]+)", text, re.IGNORECASE)
    if goal_match:
        fields["goal"] = goal_match.group(1).strip()

    return fields


def update_profile(data: dict) -> dict:
    session_id = data["session_id"]
    if session_id not in profile_store:
        profile_store[session_id] = {}

    extracted = extract_profile_fields(data["input"])
    profile_store[session_id].update(extracted)

    return {
        "input": data["input"],
        "profile": profile_store[session_id],
    }


if __name__ == "__main__":
    llm = get_chat_model()

    prompt = ChatPromptTemplate.from_template(
        """
User profile:
{profile}

User message:
{input}

Respond with personalized advice using profile fields when present.
""".strip()
    )

    chain = RunnablePassthrough() | RunnableLambda(update_profile) | prompt | llm

    session = "entity-demo"
    chain.invoke(
        {
            "session_id": session,
            "input": "My name is Asha. I use Python. My goal is build a memory chatbot.",
        }
    )
    result = chain.invoke(
        {
            "session_id": session,
            "input": "What should I study next tonight?",
        }
    )

    print(result.content)
    print("\nStored profile:")
    print(profile_store[session])
