from pathlib import Path
import sys
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from common.models import get_chat_model


class TopicMetadata(BaseModel):
    topic: str = Field(description="The LangChain topic")
    difficulty: str = Field(default="beginner")
    prerequisite: Optional[str] = Field(
        default=None,
        description="A concept the learner should know first, if any",
    )
    note: Optional[str] = Field(
        default=None,
        description="Any optional extra advice for the learner",
    )


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    structured_llm = llm.with_structured_output(TopicMetadata)

    result = structured_llm.invoke(
        "Create metadata for the topic 'output parsers'. Include prerequisite only if needed."
    )
    print(result.model_dump_json(indent=2))
