import asyncio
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


async def run_turn(chain, session_id: str, user_input: str):
    config = {"configurable": {"session_id": session_id}}
    return await chain.ainvoke({"input": user_input}, config=config)


async def main():
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Keep context per session."),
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

    await asyncio.gather(
        run_turn(chain, "user-a", "My city is Pune."),
        run_turn(chain, "user-b", "My city is Kochi."),
    )

    a = await run_turn(chain, "user-a", "Which city did I mention?")
    b = await run_turn(chain, "user-b", "Which city did I mention?")

    print("User A:", a.content)
    print("User B:", b.content)


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    asyncio.run(main())
