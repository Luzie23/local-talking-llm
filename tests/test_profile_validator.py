import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.profile_validator import (
    PatientProfile,
    load_patient_profile,
)


PROFILE_PATH = (
    Path(__file__).resolve().parents[1]
    / "study_content"
    / "patient_profiles"
    / "P1_bipolar_cooperative.json"
)


class TestPatientProfile:

    def test_existing_profile_loads_successfully(self):
        profile = load_patient_profile(PROFILE_PATH)

        assert profile.profile_id == "P1"
        assert profile.profile_version == "1.0"
        assert profile.interaction_style == "Cooperative"

    def test_invalid_interaction_style_is_rejected(self):
        profile_data = json.loads(
            PROFILE_PATH.read_text(encoding="utf-8")
        )

        profile_data["interaction_style"] = "Aggressive"

        with pytest.raises(ValidationError):
            PatientProfile.model_validate(profile_data)

    def test_missing_profile_id_is_rejected(self):
        profile_data = json.loads(
            PROFILE_PATH.read_text(encoding="utf-8")
        )

        del profile_data["profile_id"]

        with pytest.raises(ValidationError):
            PatientProfile.model_validate(profile_data)

    def test_unknown_fields_are_rejected(self):
        profile_data = json.loads(
            PROFILE_PATH.read_text(encoding="utf-8")
        )

        profile_data["unknown_field"] = "unexpected"

        with pytest.raises(ValidationError):
            PatientProfile.model_validate(profile_data)

    def test_nonexistent_profile_raises_error(self):
        with pytest.raises(FileNotFoundError):
            load_patient_profile("nonexistent_profile.json")

    def test_all_patient_profiles_load_successfully(self):
        profile_dir = PROFILE_PATH.parent

        profile_files = sorted(profile_dir.glob("P*.json"))

        assert len(profile_files) == 6

        profiles = [
            load_patient_profile(path)
            for path in profile_files
        ]

        assert {p.profile_id for p in profiles} == {
            "P1", "P2", "P3", "P4", "P5", "P6"
        }

        assert {p.interaction_style for p in profiles} == {
            "Cooperative",
            "Reluctant",
            "Vague",
        }

        assert all(p.behavior_guidelines for p in profiles)
        assert all(
            p.clinical_profile == "Bipolar-spectrum presentation"
            for p in profiles
            if p.profile_id in {"P1", "P2", "P3"}
        )

        assert all(
            p.clinical_profile == "Major Depression"
            for p in profiles
            if p.profile_id in {"P4", "P5", "P6"}
        )

    def test_profiles_share_same_clinical_information(self):
        profile_dir = PROFILE_PATH.parent

        profiles = {
            path.stem: load_patient_profile(path)
            for path in profile_dir.glob("P*.json")
        }

        p1 = profiles["P1_bipolar_cooperative"]
        p2 = profiles["P2_bipolar_reluctant"]
        p3 = profiles["P3_bipolar_vague"]

        assert p1.patient == p2.patient == p3.patient
        assert p1.timeline == p2.timeline == p3.timeline
        assert p1.positive_findings == p2.positive_findings == p3.positive_findings
        assert p1.negative_findings == p2.negative_findings == p3.negative_findings
        assert p1.uncertain_information == p2.uncertain_information == p3.uncertain_information
        assert p1.disclosure_rules == p2.disclosure_rules == p3.disclosure_rules

    def test_depression_profiles_share_same_clinical_information(self):
        profile_dir = PROFILE_PATH.parent

        profiles = {
            path.stem: load_patient_profile(path)
            for path in profile_dir.glob("P4*.json")
        }

        p4 = profiles["P4_depression_cooperative"]
        p5 = load_patient_profile(
            profile_dir / "P5_depression_reluctant.json"
        )
        p6 = load_patient_profile(
            profile_dir / "P6_depression_vague.json"
        )

        assert p4.patient == p5.patient == p6.patient
        assert p4.timeline == p5.timeline == p6.timeline
        assert p4.positive_findings == p5.positive_findings == p6.positive_findings
        assert p4.negative_findings == p5.negative_findings == p6.negative_findings
        assert p4.uncertain_information == p5.uncertain_information == p6.uncertain_information
        assert p4.disclosure_rules == p5.disclosure_rules == p6.disclosure_rules

        assert p4.interaction_style == "Cooperative"
        assert p5.interaction_style == "Reluctant"
        assert p6.interaction_style == "Vague"