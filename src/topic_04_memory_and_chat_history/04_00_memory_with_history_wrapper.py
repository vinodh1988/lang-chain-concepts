from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from common.models import get_chat_model


store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


if __name__ == "__main__":
    llm = get_chat_model()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful tutor. Use prior chat context when relevant."),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )

    chain = prompt | llm
    chain_with_memory = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    config = {"configurable": {"session_id": "demo-user-1"}}
    r1 = chain_with_memory.invoke({"input": "My favorite topic is RAG."}, config=config)
    print("Turn 1:", r1.content)

    print("history after turn 1:", get_session_history("demo-user-1").messages)
    x=input("Press Enter to continue to turn 2...")
    r2 = chain_with_memory.invoke({"input": "What did I say my favorite topic is? and you know i know 5 computer languages"}, config=config)
    print("Turn 2:", r2.content)
    print("history after turn 1:", get_session_history("demo-user-1").messages)
    x=input("Press Enter to continue to turn 2...")
    r3 = chain_with_memory.invoke({"input": "how many languages did i say i know? what was my favorite topic? Just give one words answers"}, config=config)
    print("Turn 2:", r3.content)
