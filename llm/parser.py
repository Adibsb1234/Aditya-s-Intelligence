from pydantic import BaseModel, Field, ValidationError, field_validator
from typing import List, Literal

LABELS = ("Scam", "Not Scam", "Uncertain")


class ScamDetectionOutput(BaseModel):
    label: Literal["Scam", "Not Scam", "Uncertain"] = Field(..., description="Scam | Not Scam | Uncertain")
    reasoning: str = Field(..., description="Step-by-step analysis of why the label was assigned")
    intent: str = Field(..., description="Short description of the user's intent")
    risk_factors: List[str] = Field(..., description="List of red flags identified in the message")

    @field_validator("label", mode="before")
    @classmethod
    def normalize_label(cls, value):
        """Accept harmless variations like 'scam' or ' NOT SCAM ' and map them to the canonical label."""
        if isinstance(value, str):
            for label in LABELS:
                if value.strip().lower() == label.lower():
                    return label
        return value


def validate_output(response: dict) -> ScamDetectionOutput:
    """
    Validate and return structured ScamDetectionOutput model.

    Args:
        response: Dictionary containing the LLM response data

    Returns:
        Validated ScamDetectionOutput instance

    Raises:
        ValueError: If validation fails with details about what went wrong
    """
    try:
        return ScamDetectionOutput(**response)
    except ValidationError as e:
        raise ValueError(f"LLM output failed schema validation: {str(e)}")
