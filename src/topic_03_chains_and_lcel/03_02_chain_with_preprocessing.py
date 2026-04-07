from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from common.models import get_chat_model


def normalize_input(raw_text: str) -> dict[str, str]:
    cleaned = raw_text.strip().lower()
    print("cleaned:",cleaned)
    return {"topic": cleaned}


if __name__ == "__main__":
    llm = get_chat_model()

    preprocess = RunnableLambda(normalize_input)
    prompt = ChatPromptTemplate.from_template(
        "Give one beginner example of how '{topic}' is used in an LLM app."
    )

    chain = preprocess | prompt | llm | StrOutputParser()
    result = chain.invoke(" Prompt Templates ")
    print(result)
