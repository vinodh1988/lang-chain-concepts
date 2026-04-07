from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from common.models import get_chat_model


store: dict[str, InMemoryChatMessageHistory] = {}
WINDOW_MESSAGES = 12


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


def trim_history(history: InMemoryChatMessageHistory) -> None:
    messages: list[BaseMessage] = history.messages
    if len(messages) > WINDOW_MESSAGES:
        history.messages = messages[-WINDOW_MESSAGES:]


if __name__ == "__main__":
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Use recent conversation context only."),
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

    config = {"configurable": {"session_id": "window-demo"}}
    names= ["Alice", "Bob", "Charlie", "David", "Eve", "Frank", "Grace"]
    for i in range(1, 8):
        chain.invoke({"input": f"Remember this name: {names[i-1]} in the response just say 'ok i remember'"}, config=config)
        print(len(get_session_history("window-demo").messages))
        print("--------------------------------------------")
        for x in get_session_history("window-demo").messages:
            print(x.content)
        print
        trim_history(get_session_history("window-demo"))

  

    result = chain.invoke(
        {"input": "tell all the namesi asked you to remember."},
        config=config,
    )
    trim_history(get_session_history("window-demo"))

    print(result.content)
    print("Stored messages:", len(get_session_history("window-demo").messages))
  
