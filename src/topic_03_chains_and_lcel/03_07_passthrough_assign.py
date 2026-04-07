from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from common.models import get_chat_model


def choose_level(data: dict[str, str]) -> str:
    if data["topic"].lower() in {"lcel", "runnablepassthrough", "chain composition"}:
        return "intermediate"
    return "beginner"


def choose_study_goal(data: dict[str, str]) -> str:
    return f"understand how to use {data['topic']} in a real LangChain pipeline"


if __name__ == "__main__":
    llm = get_chat_model()
    parser = StrOutputParser()

    prompt = ChatPromptTemplate.from_template(
        """
You are creating a short study note for a learner.

Original topic: {topic}
Learner level: {level}
Study goal: {study_goal}

Explain the topic in 3 parts:
1. What it is
2. Why RunnablePassthrough.assign is useful here
3. One practical use case

also dont forget to include topic, level and study goal in the note
""".strip()
 
    )

    chain = (
        RunnablePassthrough.assign(
            level=choose_level,
            study_goal=choose_study_goal,
        )
        | prompt
        | llm
        | parser
    )

    payload = {"topic": "RunnablePassthrough"}
    result = chain.invoke(payload)

    print("Original input preserved by RunnablePassthrough:")
    print(payload)
    print("\nGenerated study note:")
    print(result)
