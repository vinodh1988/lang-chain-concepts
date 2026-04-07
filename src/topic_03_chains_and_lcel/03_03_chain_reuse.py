from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()
    parser = StrOutputParser()

    explain_prompt = ChatPromptTemplate.from_template(
        "Explain '{topic}' for a beginner in 2 sentences."
    )
    example_prompt = ChatPromptTemplate.from_template(
        "Give one small real-world example of '{topic}'."
    )

    explain_chain = explain_prompt | llm | parser
    example_chain = example_prompt | llm | parser

    topic = "structured output"
    print("Explanation:")
    print(explain_chain.invoke({"topic": topic}))

    print("\nExample:")
    print(example_chain.invoke({"topic": topic}))
