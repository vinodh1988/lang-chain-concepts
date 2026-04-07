from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a concise classifier."),
            (
                "human",
                "Classify the support ticket into one label: billing, technical, account.\n"
                "Ticket: {ticket}",
            ),
        ]
    )

    chain = prompt | llm
    while True:
        ticket = input("Enter a support ticket (or 'quit' to exit): ")
        if ticket.lower() == "quit":
            break
        result = chain.invoke({"ticket": ticket})
        print("Zero-shot output:")
        print(result.content)
