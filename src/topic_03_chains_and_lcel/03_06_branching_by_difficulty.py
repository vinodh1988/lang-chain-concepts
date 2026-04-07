from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model()
    parser = StrOutputParser()

    beginner_chain = (
        ChatPromptTemplate.from_template(
            "Explain '{topic}' for a beginner using simple words."
        )
        | llm
        | parser
    )
    advanced_chain = (
        ChatPromptTemplate.from_template(
            "Explain '{topic}' for an experienced engineer with technical depth."
        )
        | llm
        | parser
    )

    router = RunnableBranch(
        (lambda x: x["level"] == "beginner", beginner_chain),
        advanced_chain,
    )

    result = router.invoke({"topic": "chain composition", "level": "beginner"})
    print(result)
