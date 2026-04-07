import math
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from common.models import get_chat_model


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    print(f"Tool called: multiply({a}, {b})")
    return a * b

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    print(f"Tool called: add({a}, {b})")
    return a + b


@tool
def circle_area(radius: float) -> float:
    """Compute area of a circle."""
    print(f"Tool called: circle_area(radius={radius})")
    return math.pi * radius * radius


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    tools = [add, multiply, circle_area]
    tools_by_name = {tool_.name: tool_ for tool_ in tools}
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are a math assistant. Use tools for all numeric calculations. "
                
            )
        ),
        HumanMessage(
            content="find the perimeter of rectangle with length:10 and width:5, if the perimeter is greater than 20 categorize it is as bigspace, what if there are five such rectangles, what will be the area"
        ),
    ]

    for _ in range(6):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if not ai_message.tool_calls:
            print(ai_message.content)
            break

        for tool_call in ai_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})
            tool_result = tools_by_name[tool_name].invoke(tool_args)
            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"],
                    name=tool_name,
                )
            )
    else:
        print("Agent did not finish within the tool-call limit.")
