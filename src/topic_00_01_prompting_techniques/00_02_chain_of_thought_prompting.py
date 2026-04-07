from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a careful reasoning assistant. Solve in short numbered steps, then final answer.",
            ),
            (
                "human",
                "A shop sells pens in packs of 3. I need 14 pens. "
                "How many packs should I buy and how many pens will be extra?",
            ),
        ]
    )

    chain = prompt | llm
    result = chain.invoke({})

    print("Chain-of-thought style output:")
    print(result.content)
