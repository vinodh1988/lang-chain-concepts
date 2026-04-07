from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from common.models import get_chat_model


class ConceptSummary(BaseModel):
    name: str = Field(description="Concept name")
    definition: str = Field(description="One-line definition")
    when_to_use: str = Field(description="When this concept is useful")


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    structured_llm = llm.with_structured_output(ConceptSummary)

    result = structured_llm.invoke(
        "Return a structured summary for the concept: Retrieval-Augmented Generation (RAG)."
    )

    print(result.model_dump_json(indent=2))
