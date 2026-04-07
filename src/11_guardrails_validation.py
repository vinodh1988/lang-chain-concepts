from pydantic import BaseModel, Field, ValidationError

from common.models import get_chat_model


class SafeAnswer(BaseModel):
    answer: str = Field(min_length=10, max_length=200)
    confidence: float = Field(ge=0.5, le=1.0)


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    structured_llm = llm.with_structured_output(SafeAnswer)

    try:
        output = structured_llm.invoke(
            "give some key info about india"
        )
        print(output.model_dump_json(indent=2))
    except ValidationError as exc:
        print("Validation failed:")
        print(exc)
