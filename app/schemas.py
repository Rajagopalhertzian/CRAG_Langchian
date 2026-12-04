from typing import Literal
from pydantic import BaseModel, Field, model_validator


RouteLabel = Literal["Correct", "Ambiguous", "Incorrect"]


class RetrievalAssessment(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    label: RouteLabel
    rationale: str
    useful_chunk_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_score_label(self):
        if self.label == "Correct" and self.score < 0.5:
            raise ValueError("Correct label is inconsistent with a very low score")
        if self.label == "Incorrect" and self.score > 0.8:
            raise ValueError("Incorrect label is inconsistent with a very high score")
        return self


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    mode: Literal["rag", "crag"] = "crag"
    use_web: bool = True


class AskResponse(BaseModel):
    answer: str
    mode: str
    route: str
    sources: list[dict]
    trace: dict
