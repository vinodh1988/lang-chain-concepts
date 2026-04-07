from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_template(
        "Give one concise use case for '{topic}' in LangChain."
    )
    chain = prompt | llm | StrOutputParser()

    topics = [
        {"topic": "prompts"},
        {"topic": "structured output"},
        {"topic": "chains"},
    ]

    results = chain.batch(topics)
    for item, result in zip(topics, results, strict=True):
        print(f"{item['topic']}: {result}")
