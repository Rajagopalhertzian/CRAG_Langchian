import pytest
from pydantic import ValidationError
from app.schemas import RetrievalAssessment


def test_valid_assessment():
    result = RetrievalAssessment(
        score=0.9, label="Correct", rationale="Direct support",
        useful_chunk_ids=["abc"],
    )
    assert result.label == "Correct"


def test_score_bounds():
    with pytest.raises(ValidationError):
        RetrievalAssessment(score=1.5, label="Correct", rationale="bad")


def test_inconsistent_label_rejected():
    with pytest.raises(ValidationError):
        RetrievalAssessment(score=0.1, label="Correct", rationale="bad")
