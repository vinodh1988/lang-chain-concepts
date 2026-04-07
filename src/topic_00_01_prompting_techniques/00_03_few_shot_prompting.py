from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate

from common.models import get_chat_model


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Extract intent in the format: intent=<label>. Use only one label."),
            (
                "human",
                "Example 1\nInput: I forgot my password\nOutput: intent=account\n\n"
                "Example 2\nInput: My internet is disconnecting every hour\nOutput: intent=technical\n\n"
                "Example 3\nInput: Why is my invoice higher this month?\nOutput: intent=billing\n\n"
                "Now classify:\nInput: {ticket}\nOutput:",
            ),
        ]
    )

    chain = prompt | llm
    result = chain.invoke({"ticket": "My card was billed two times for one order."})

    print("Few-shot output:")
    print(result.content)
