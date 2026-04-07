from pathlib import Path
import sys
from typing import TypedDict

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langgraph.graph import END, StateGraph

from common.models import get_chat_model


class GraphState(TypedDict):
    question: str
    answer: str


def answer_node(state: GraphState) -> GraphState:
    llm = get_chat_model()
    response = llm.invoke(f"Answer briefly: {state['question']}")
    return {"question": state["question"], "answer": response.content}


if __name__ == "__main__":
    graph = StateGraph(GraphState)
    graph.add_node("answer", answer_node)
    graph.set_entry_point("answer")
    graph.add_edge("answer", END)

    app = graph.compile()
    result = app.invoke({"question": "What is LangGraph in one paragraph?", "answer": ""})
    print(result["answer"])
