from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from common.models import get_chat_model


class StepItem(BaseModel):
    step_number: int = Field(ge=1)
    action: str = Field(description="The step the learner should do")


class StudyGuide(BaseModel):
    topic: str = Field(description="The main topic")
    goals: list[str] = Field(description="Short learning goals")
    steps: list[StepItem] = Field(description="Ordered steps to study the topic")


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    structured_llm = llm.with_structured_output(StudyGuide)

    result = structured_llm.invoke(
        "Create a short study guide for learning LangChain chains."
    )
    print(result.model_dump_json(indent=2))
