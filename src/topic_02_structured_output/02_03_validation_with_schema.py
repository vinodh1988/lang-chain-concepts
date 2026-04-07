from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from common.models import get_chat_model


class LessonPlan(BaseModel):
    title: str = Field(min_length=5, max_length=80)
    level: str = Field(description="Beginner, intermediate, or advanced")
    duration_minutes: int = Field(ge=1, le=180)


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    structured_llm = llm.with_structured_output(LessonPlan)

    result = structured_llm.invoke(
        "Create a beginner lesson plan for learning LangChain prompts in 30 minutes."
    )
    print(result.model_dump_json(indent=2))
