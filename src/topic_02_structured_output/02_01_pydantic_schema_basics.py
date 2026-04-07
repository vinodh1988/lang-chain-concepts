from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from common.models import get_chat_model


class TopicCard(BaseModel):
    topic: str = Field(description="The concept name")
    summary: str = Field(description="A short beginner summary")
    example: str = Field(description="One practical example")


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    structured_llm = llm.with_structured_output(TopicCard)

    result = structured_llm.invoke(
        "Create a structured beginner card for the LangChain concept: prompt templates."
    )
    print(result.model_dump_json(indent=2))
