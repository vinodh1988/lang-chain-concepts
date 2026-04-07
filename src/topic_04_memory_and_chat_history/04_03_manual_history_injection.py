from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Use provided history to personalize the response."),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ]
    )

    chain = prompt | llm

    history = [
        HumanMessage(content="I am preparing for a LangChain interview."),
        AIMessage(content="Great, we can focus on chains, memory, and RAG."),
        HumanMessage(content="I struggle most with memory patterns."),
    ]

    result = chain.invoke(
        {
            "history": history,
            "input": "Give me a 3-step plan for tonight based on my context.",
        }
    )

    print(result.content)
