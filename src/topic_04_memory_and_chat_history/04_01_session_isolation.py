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
            ("system", "Answer using chat context for each user session only."),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ]
    )

    chain = RunnableWithMessageHistory(
        prompt | llm,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    alice = {"configurable": {"session_id": "alice"}}
    bob = {"configurable": {"session_id": "bob"}}

    chain.invoke({"input": "My pet is Milo."}, config=alice)
    chain.invoke({"input": "My pet is Coco."}, config=bob)

    a = chain.invoke({"input": "What is my pet name? and i have another pet too named tiger"}, config=alice)
    b = chain.invoke({"input": "What is my pet name?"}, config=bob)

    print("Alice:", a.content)
    print("Bob:", b.content)
     
    a = chain.invoke({"input": "do i have another pet? one sentence answer"}, config=alice)
    b = chain.invoke({"input": "do i have another pet? one sentence answer"}, config=bob)
    
    print("Alice:", a.content)
    print("Bob:", b.content)