from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()
    parser = StrOutputParser()

    summary_chain = (
        ChatPromptTemplate.from_template(
            "Summarize the concept '{topic}' in 3 short bullet points."
        )
        | llm
        | parser
    )

    quiz_chain = (
        ChatPromptTemplate.from_template(
            "Using this summary:\n{summary}\n\nCreate 3 quiz questions for a beginner."
        )
        | llm
        | parser
    )

    summary = summary_chain.invoke({"topic": "LangChain chains"})
    quiz = quiz_chain.invoke({"summary": summary})

    print("Summary:")
    print(summary)
    print("\nQuiz:")
    print(quiz)
