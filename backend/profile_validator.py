"""Validation and loading utilities for fictional patient profiles."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PatientDetails(BaseModel):
    """Basic demographic and background information."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(gt=0)
    gender: str = Field(min_length=1)
    language: str = Field(min_length=1)
    background: str = Field(min_length=1)


class PatientProfile(BaseModel):
    """Validated structure of a fictional patient profile."""

    model_config = ConfigDict(extra="forbid")

    profile_id: str = Field(min_length=1)
    profile_version: str = "1.0"

    clinical_profile: str = Field(min_length=1)

    interaction_style: Literal[
        "Cooperative",
        "Reluctant",
        "Vague",
    ]
    behavior_guidelines: list[str] = Field(min_length=1)

    patient: PatientDetails
    presenting_context: str = Field(min_length=1)

    timeline: dict[str, Any]

    positive_findings: dict[str, Any] = Field(default_factory=dict)
    clinical_details: dict[str, str] = Field(default_factory=dict)
    negative_findings: dict[str, Any] = Field(default_factory=dict)

    uncertain_information: list[str] = Field(default_factory=list)
    disclosure_rules: dict[str, str]


def load_patient_profile(path: str | Path) -> PatientProfile:
    """Load a JSON patient profile and validate its structure."""

    profile_path = Path(path)

    if not profile_path.is_file():
        raise FileNotFoundError(
            f"Patient profile not found: {profile_path}"
        )

    with profile_path.open("r", encoding="utf-8") as file:
        profile_data = json.load(file)

    return PatientProfile.model_validate(profile_data)