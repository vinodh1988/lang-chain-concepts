from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_template(
        "Give a practical example where '{topic}' is useful in an LLM app."
    )
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({"topic": "tool calling"})
    print(answer)
