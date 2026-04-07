from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field, ValidationError, field_validator

from common.models import get_chat_model


class SafeConceptNote(BaseModel):
    topic: str = Field(description="The topic being explained")
    explanation: str = Field(min_length=20, max_length=300)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("topic")
    @classmethod
    def topic_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("topic must not be blank")
        return cleaned


def ask_model():
    llm = get_chat_model(temperature=0)
    structured_llm = llm.with_structured_output(SafeConceptNote)
    return structured_llm.invoke(
        "Explain prompt injection risk for a beginner and include a confidence score."
    )


if __name__ == "__main__":
    try:
        result = ask_model()
        print(result.model_dump_json(indent=2))
    except ValidationError as exc:
        print("Validation failed. The output did not match the schema.")
        print(exc)
