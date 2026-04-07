from pathlib import Path
import math
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent   

from common.models import get_chat_model


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    print(f"Multiplying {a} and {b}")
    return a * b


@tool
def circle_area(radius: float) -> float:
    """Compute area of a circle."""
    print(f"Calculating area of a circle with radius {radius}")
    return math.pi * radius * radius


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    tools = [multiply, circle_area]

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a math assistant. Use tools when computation is needed."),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    result = executor.invoke(
        {"input": "If radius is 3, what is the circle area and what is twice that value?"}
    )
    print(result["output"])
