from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()

    prompt = ChatPromptTemplate.from_template(
        "Explain the LangChain concept '{concept}' in 3 beginner-friendly sentences."
    )

    chain = prompt | llm
    result = chain.invoke({"concept": "chat models"})
    print(result.content)
