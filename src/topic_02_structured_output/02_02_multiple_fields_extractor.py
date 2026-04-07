from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from common.models import get_chat_model


class ComparisonResult(BaseModel):
    concept_a: str = Field(description="First concept")
    concept_b: str = Field(description="Second concept")
    difference: str = Field(description="Main difference")
    use_case_a: str = Field(description="Where concept A helps")
    use_case_b: str = Field(description="Where concept B helps")


if __name__ == "__main__":
    llm = get_chat_model(temperature=0)
    structured_llm = llm.with_structured_output(ComparisonResult)

    result = structured_llm.invoke(
        "Compare prompts and output parsers for a beginner."
    )
    print(result.model_dump_json(indent=2))
