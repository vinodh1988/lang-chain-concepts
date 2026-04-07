from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()
    parser = StrOutputParser()

    summary_chain = (
        ChatPromptTemplate.from_template("Summarize '{topic}' in 2 sentences.")
        | llm
        | parser
    )
    example_chain = (
        ChatPromptTemplate.from_template("Give one beginner example for '{topic}'.")
        | llm
        | parser
    )

    parallel_chain = RunnableParallel(summary=summary_chain, example=example_chain)
    result = parallel_chain.invoke({"topic": "LCEL"})

    print("Summary:")
    print(result["summary"])
    print("\nExample:")
    print(result["example"])
