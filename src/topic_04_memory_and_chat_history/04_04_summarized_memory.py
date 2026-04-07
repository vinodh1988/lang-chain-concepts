from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_classic.chains import ConversationChain
from langchain_classic.memory import ConversationSummaryMemory

from common.models import get_chat_model


def main() -> None:
    # Use project-configured provider/model from common.models.
    llm = get_chat_model(temperature=0)

    # Create summarized memory.
    memory = ConversationSummaryMemory(llm=llm)

    # Create a conversation chain with summarized memory.
    conversation = ConversationChain(
        llm=llm,
        memory=memory,
        verbose=True,
    )

    # Have a conversation.
    response1 = conversation.predict(input="Hi! My name is Alice and I work as a software engineer.")
    print("Response 1:", response1)

    response2 = conversation.predict(input="I have 5 years of experience in Python development.")
    print("Response 2:", response2)

    response3 = conversation.predict(input="What do you know about me?")
    print("Response 3:", response3)

    # Print the generated summary memory.
    print("\nMemory Summary:")
    print(memory.buffer)


if __name__ == "__main__":
    main()