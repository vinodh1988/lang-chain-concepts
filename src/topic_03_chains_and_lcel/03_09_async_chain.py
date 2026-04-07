import asyncio
import time
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


async def run_one(chain, topic: str) -> str:
    return await chain.ainvoke({"topic": topic})


async def main():
    llm = get_chat_model()
    prompt = ChatPromptTemplate.from_template(
        "Explain '{topic}' for a beginner in 2 concise sentences."
    )
    chain = prompt | llm | StrOutputParser()

    topics = [
        "async chains",
        "batch processing",
        "parallel runnables",
        "branching chains",
    ]

    # Baseline: run requests one by one.
    start_seq = time.perf_counter()
    sequential_results = []
    for topic in topics:
        sequential_results.append(await run_one(chain, topic))
    end_seq = time.perf_counter()

    # True async pattern: run independent requests concurrently.
    start_con = time.perf_counter()
    concurrent_results = await asyncio.gather(
        *(run_one(chain, topic) for topic in topics)
    )
    end_con = time.perf_counter()

    print("Sequential results:")
    for topic, result in zip(topics, sequential_results, strict=True):
        print(f"- {topic}: {result}")

    print("\nConcurrent results:")
    for topic, result in zip(topics, concurrent_results, strict=True):
        print(f"- {topic}: {result}")

    print("\nTiming:")
    print(f"Sequential: {end_seq - start_seq:.2f}s")
    print(f"Concurrent: {end_con - start_con:.2f}s")


if __name__ == "__main__":
    # On Windows, selector policy is often more stable for mixed async I/O stacks.
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    try:
        asyncio.run(main())
    except RuntimeError as exc:
        if "Event loop is closed" not in str(exc):
            raise

        # Fallback path for environments that close the default loop unexpectedly.
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(main())
        finally:
            loop.close()
