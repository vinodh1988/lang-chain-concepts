from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a concise LangChain tutor."),
            ("human", "Explain {topic} in 5 bullet points for a beginner."),
        ]
    )

    chain = prompt | llm
    result = chain.invoke({"topic": "LangChain prompt templates"})
    print(result.content)
