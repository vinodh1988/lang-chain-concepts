from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a patient teacher for beginners learning LangChain."),
            ("human", "What is a system message?"),
            (
                "human",
                "Now compare system, human, and AI messages in a simple table.",
            ),
        ]
    )

    chain = prompt | llm
    result = chain.invoke({})
    print(result.content)
