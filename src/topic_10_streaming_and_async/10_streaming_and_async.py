import asyncio
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


async def run_async_demo():
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_template("Summarize {topic} in one short paragraph.")
    chain = prompt | llm

    result = await chain.ainvoke({"topic": "LCEL async execution"})
    print("Async result:")
    print(result.content)


def run_streaming_demo():
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_template("Write 4 short points about {topic}.")
    chain = prompt | llm

    print("\nStreaming tokens:")
    for chunk in chain.stream({"topic": "LangChain streaming"}):
        if hasattr(chunk, "content"):
            print(chunk.content, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(run_async_demo())
    run_streaming_demo()
