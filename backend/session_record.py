
"""
SESSION RECORD
================
Builds and saves the researcher-only record of one interview.
JSON remains available as a local backup, while PostgreSQL provides
structured persistence when database_enabled is enabled.
"""

# EMSAG: 03.11.2026
# Extend SessionRecorder with optional PostgreSQL persistence while preserving JSON recording.

import json
import os
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone

from backend.database.recorder_repository import (
    SessionUnavailableError,
    create_interview_session,
    has_audio_consent,
    locked_session,
    save_session_snapshot,
    session_status,
    without_credentials,
)


RECORDS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "session_records",
)


def _now() -> str:
    """Current UTC time as an ISO string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_item_record(
    item: dict,
    item_turns: list[dict],
    status: str,
    judgment=None,
    skip_reason: str | None = None,
    decision=None,
    clarifications_used: int = 0,
) -> dict:
    """Assemble the record for one closed interview item."""

    record = {
        "item_id": item["id"],
        "criterion_id": item.get("criterion_id"),
        "criterion_code": item.get("criterion_code"),
        "question": item["text"],
        "status": status,
        "skip_reason": skip_reason,
        "turns": item_turns,
        "clarifications_used": clarifications_used,
        "closed_at": _now(),
    }

    if item.get("source_page") is not None:
        record["source_page"] = item["source_page"]

    source_fields = {
        field: item[f"{field}_source"] for field in ("text", "intro", "clarification")
        if item.get(f"{field}_source")
    }
    if source_fields:
        record["source_fields"] = source_fields

    if item.get("safety_relevant"):
        record["safety_relevant"] = True

    if judgment is not None:
        record["judgment"] = {
            "intent": judgment.intent,
            "sufficiency": judgment.sufficiency,
            "missing_information": judgment.missing_information,
            "evidence_quote": judgment.evidence_quote,
            "source_turn_number": judgment.source_turn_number,
            "reasoning": judgment.reasoning,
            "validation_notes": judgment.validation_notes,
        }
        if status == "answered" and item.get("evidence_screen") and item.get("binary_screen"):
            record["screen_answer"] = judgment.screen_answer

    if decision is not None:
        record["decision"] = {
            "action": decision.action,
            "reason": decision.reason,
        }

    return record


class SessionRecorder:
    """Keeps the JSON and optional PostgreSQL records of one interview."""

    def __init__(
        self,
        guide,
        directory: str = RECORDS_DIR,
        enabled: bool = True,
        database_enabled: bool = False,
    ):
        """
        Args:
            guide: The InterviewGuide whose records are saved.
            directory: Directory for JSON session records.
            enabled: Enable or disable JSON recording.
            database_enabled: Enable or disable PostgreSQL persistence.
        """
        self.guide = guide
        self.directory = directory
        self.enabled = enabled
        self.database_enabled = database_enabled
        self.metadata: dict = {}

        self.participant_id: str | None = None
        self.session_id: str | None = None
        self.pseudonym: str | None = None
        self.generated_participant_code: str | None = None

        self.start()

    def start(
        self,
        participant_code=None,
        historical_retrieval_consent=False,
        *,
        study_mode="researcher_test",
        research_consent=False,
        research_consent_at=None,
        consent_version=None,
        audio_consent=False,
        experimental_condition=None,
        database_enabled=None,
    ):
        self.started_at = _now()
        self.system_events = []
        # Judgments and navigation steps of the running reply. They are written together
        # with the interview state, so a failed save never leaves half a reply behind.
        self._pending: list[tuple[str, dict]] = []
        self.metadata = {}

        self.historical_retrieval_consent = historical_retrieval_consent

        self.participant_id = None
        self.session_id = None
        self.pseudonym = None
        self.generated_participant_code = None

        if study_mode not in {
            "real_participant",
            "patient_simulation",
            "researcher_test",
        }:
            raise ValueError(f"Unsupported study mode: {study_mode}")

        # Only real, consented participants may use the research database.
        persist_to_database = (
            self.database_enabled
            if database_enabled is None
            else database_enabled
        )

        if study_mode != "real_participant":
            persist_to_database = False

            if participant_code is not None:
                raise ValueError(
                    "Participant codes cannot be used in test or simulation mode."
                )

        if study_mode == "real_participant":
            if research_consent is not True:
                raise ValueError("Research consent is required.")

            if not isinstance(consent_version, str) or not consent_version.strip():
                raise ValueError("Consent version is required.")

            if type(audio_consent) is not bool:
                raise ValueError("Audio consent must be explicitly provided.")

            if (
                isinstance(experimental_condition, str)
                and experimental_condition.lower().endswith("_speech")
                and audio_consent is not True
            ):
                raise ValueError("Audio consent is required for speech conditions.")

            if not persist_to_database:
                raise ValueError(
                    "Real participant sessions must be persisted to the research database."
                )

        self.database_enabled = persist_to_database
        self.metadata = {
            "study_mode": study_mode,
            "research_consent": research_consent,
            "research_consent_at": research_consent_at,
            "consent_version": consent_version,
            "audio_consent": audio_consent,
            "experimental_condition": experimental_condition,
        }

        if self.database_enabled:
            (
                self.participant_id,
                self.session_id,
                self.pseudonym,
                self.generated_participant_code,
            ) = create_interview_session(
                self.guide,
                participant_code=participant_code,
                historical_retrieval_consent=historical_retrieval_consent,
                research_consent=research_consent,
                research_consent_at=research_consent_at,
                consent_version=consent_version,
                audio_consent=audio_consent,
                experimental_condition=experimental_condition,
                study_mode=study_mode,
            )

        # V17 (MAGI-37): the session ID in the name ties the file to its owner even if the
        # content is damaged, and two starts in the same second get two files.
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.file_path = os.path.join(
            self.directory,
            f"{self.guide.guide_id}_{timestamp}_{self.session_id or uuid.uuid4()}.json",
        )

    def log_system_event(
        self,
        item_id: str | None,
        kind: str,
        detail: str,
    ) -> None:
        """Log a technical event separately from participant responses."""

        self.system_events.append({
            "at": _now(),
            "item_id": item_id,
            "kind": kind,
            "detail": without_credentials(detail)[:500],
        })


    # EMSAG: 03.11.2026
    # Persist every Judgment Agent evaluation without overwriting previous assessments.
    def record_judgment(self, item_id: str, judgment) -> None:
        if not self.database_enabled:
            return

        if not self.session_id:
            raise RuntimeError("No active database session.")

        self._pending.append(("judgment", {"item_id": item_id, "judgment": judgment.model_dump()}))

    # EMSAG: 03.11.2026
    # Persist proposed, validated and actually executed navigation information separately.
    def record_navigation(
        self,
        item_id: str,
        proposed,
        validated,
        executed_next_item_id: str | None,
    ) -> None:
        if not self.database_enabled:
            return

        if not self.session_id:
            raise RuntimeError("No active database session.")

        self._pending.append(("navigation", {
            "item_id": item_id,
            "proposed": proposed.model_dump(),
            "validated": validated.model_dump(),
            "executed_next_item_id": executed_next_item_id,
        }))

    def snapshot(self) -> tuple[int, int]:
        """Position before a reply, for restore() if the reply cannot be stored."""
        return len(self.system_events), len(self._pending)

    def restore(self, snapshot: tuple[int, int]) -> None:
        del self.system_events[snapshot[0]:]
        del self._pending[snapshot[1]:]

    def to_dict(self) -> dict:
        """Return the current researcher-only interview record."""

        record = {
            "guide_id": self.guide.guide_id,
            "guide_version": self.guide.guide_version,
            "content_source": self.guide.content_source,
            "started_at": self.started_at,
            "updated_at": _now(),
            "status": session_status(self.guide),
            "finished": self.guide.is_finished() and not getattr(self.guide, "ended_early", False),
            "paused": self.guide.paused,
            "historical_retrieval_consent": self.historical_retrieval_consent,
            "notice": (
                "Research prototype. Not a diagnosis. "
                "'skipped' items are missing information, not negative answers. "
                "Routing decisions do not produce clinical diagnoses."
            ),
            "items": self.guide.records,
            "metadata": self.metadata,
            "system_events": self.system_events,
            "session_id": self.session_id,
            "pseudonym": self.pseudonym,
        }
        if self.guide.safety_paused and (item := self.guide.current_question()):
            record["active_item"] = build_item_record(item, self.guide.item_turns, "paused")
        return record

    def save(self) -> None:
        """Save the current record to JSON and optionally PostgreSQL."""

        # EMSAG: 03.11.2026
        # Keep JSON backups and persist structured records through the repository when enabled.
        # V17 (MAGI-37): the database decides first. If the session was deleted or withdrawn, or
        # the database cannot confirm it, no local file is written. The answers stay in memory
        # and the next successful save writes all of them.
        if self.database_enabled:
            if not self.session_id:
                raise RuntimeError(
                    "Cannot save PostgreSQL records: no active database session."
                )

            save_session_snapshot(
                session_id=self.session_id,
                guide=self.guide,
                system_events=self.system_events,
                metadata=self.metadata,
                pending=list(self._pending),
            )
            self._pending.clear()

        if self.enabled:
            try:
                with locked_session(self.session_id) if self.database_enabled else nullcontext():
                    self._write_file()
            except SessionUnavailableError:
                raise  # deleted or withdrawn in between
            except Exception as exc:
                if not self.database_enabled:
                    raise
                # The database already has the reply. Failing now would store it twice after the
                # retry; the local copy follows with the next save.
                print(f"[record] The local copy could not be written: {type(exc).__name__}")

    def _write_file(self) -> None:
        """Write next to the target and swap, so a crash never leaves half a record."""
        os.makedirs(self.directory, exist_ok=True)
        temporary = f"{self.file_path}.tmp"
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(
                self.to_dict(),
                file,
                ensure_ascii=False,
                indent=2,
            )
        os.replace(temporary, self.file_path)

    def audio_allowed(self) -> bool:
        """True while the participant's consent to audio recordings is valid."""
        return self.metadata.get("audio_consent") is True and (
            not self.database_enabled or has_audio_consent(self.session_id)
        )
