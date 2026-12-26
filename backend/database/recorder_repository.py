# EMSAG: 03.11.2026
# Persist interview data, append-only assessments, navigation decisions and system events in PostgreSQL.
import hashlib
import hmac
import os

import json
import uuid
import re
from contextlib import contextmanager
from datetime import datetime, timezone

from backend.database.connection import SessionLocal
from backend.database.models import (
    InterviewItemRecord,
    InterviewSession,
    JudgmentAssessment,
    NavigationDecision,
    Participant,
    ParticipantTurn,
    SystemEvent,
)


class SessionUnavailableError(ValueError):
    """The session was deleted or its consent withdrawn, so nothing may be saved any more."""


def _require_consented_session(db, session_id: str) -> InterviewSession:
    """Load and lock the session; a deleted or withdrawn one accepts no data (MAGI-37)."""
    interview_session = db.get(InterviewSession, session_id, with_for_update=True)
    if interview_session is None:
        raise SessionUnavailableError(f"Interview session not found: {session_id}")
    if interview_session.research_consent is not True:
        raise SessionUnavailableError(f"Research consent was withdrawn: {session_id}")
    return interview_session


# user:password@host in an address, and everything behind "Authorization:".
_SECRET_ADDRESS = re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://)[^\s/@]+@")
_SECRET_HEADER = re.compile(r"(?i)((?:proxy-)?authorization|(?:set-)?cookie)[\"']?\s*[=:][^\n]*")
_SECRET_SCHEME = re.compile(r"(?i)\b(bearer(?=\s+\S)|basic(?=\s+\S{4}))\s+[^\s\"',;)}]{4,}")
# Provider errors can quote credentials; they must not reach the record or an export.
_SECRET = re.compile(
    r"(?i)([\w-]*(?:api[_-]?key|token|secret|passw(?:or)?d|pwd|credential)[\w-]*)[\"']?\s*[=:]\s*(?:\"[^\"\n]*\"|'[^'\n]*'|[\"']?(?:(?:bearer|basic|digest|token|apikey|negotiate)\s+)?[^\s\"',;)}]+)"
)


def without_credentials(text: str) -> str:
    text = _SECRET_ADDRESS.sub(r"\1[removed]@", text or "")
    text = _SECRET_HEADER.sub(r"\1=[removed]", text)
    return _SECRET_SCHEME.sub(r"\1 [removed]", _SECRET.sub(r"\1=[removed]", text))


@contextmanager
def locked_session(session_id: str):
    """Keep withdrawal and deletion waiting while the local file is written.

    The update changes nothing. It takes the row lock in PostgreSQL and the write
    lock in SQLite, and finds no row if the session was deleted or withdrawn.
    """
    with SessionLocal() as db:
        found = db.query(InterviewSession).filter(
            InterviewSession.id == session_id, InterviewSession.research_consent.is_(True),
        ).update({InterviewSession.research_consent: True}, synchronize_session=False)
        if not found:
            db.rollback()
            raise SessionUnavailableError(f"Interview session deleted or withdrawn: {session_id}")
        try:
            yield
        finally:
            db.rollback()


def has_audio_consent(session_id: str) -> bool:
    """Current consent from the database, because it can be withdrawn during an interview."""
    with SessionLocal() as db:
        interview_session = db.get(InterviewSession, session_id)
        return bool(interview_session and interview_session.research_consent is True
                    and interview_session.audio_consent is True)


def _stable_id(session_id: str, record_key: str) -> str:
    """Generate a repeatable record ID within one interview session."""
    return str(uuid.uuid5(uuid.UUID(session_id), record_key))


def _parse_datetime(value: str | None) -> datetime:
    """Convert an ISO timestamp into a timezone-aware datetime."""
    if not value:
        return datetime.now(timezone.utc)

    parsed = datetime.fromisoformat(value)

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed

def create_interview_session(
    guide,
    participant_code: str | None = None,
    historical_retrieval_consent: bool = False,
    *,
    research_consent: bool = False,
    research_consent_at: str | datetime | None = None,
    consent_version: str | None = None,
    audio_consent: bool = False,
    experimental_condition: str | None = None,
    study_mode: str = "real_participant",
) -> tuple[str, str, str, str | None]:
    """
    Create a real research participant and interview session.

    Consent is validated before any participant/session data is inserted.
    Participant and session creation happen in one database transaction.
    """

    # Only real, explicitly consented participants may enter research tables.
    if study_mode != "real_participant":
        raise ValueError(
            "Only real_participant sessions may be stored in the research database."
        )

    if research_consent is not True:
        raise ValueError("Explicit research consent is required.")

    if not isinstance(consent_version, str) or not consent_version.strip():
        raise ValueError("A valid consent version is required.")

    if type(audio_consent) is not bool:
        raise ValueError("Audio consent must be explicitly true or false.")

    if type(historical_retrieval_consent) is not bool:
        raise ValueError("Historical retrieval consent must be explicitly true or false.")

    if (
        isinstance(experimental_condition, str)
        and experimental_condition.lower().endswith("_speech")
        and audio_consent is not True
    ):
        raise ValueError("Audio consent is required for speech conditions.")

    if research_consent_at is None:
        consent_timestamp = datetime.now(timezone.utc)
    elif isinstance(research_consent_at, str):
        consent_timestamp = _parse_datetime(research_consent_at)
    elif isinstance(research_consent_at, datetime):
        consent_timestamp = research_consent_at
        if consent_timestamp.tzinfo is None:
            consent_timestamp = consent_timestamp.replace(tzinfo=timezone.utc)
    else:
        raise ValueError("Invalid research consent timestamp.")

    with SessionLocal() as db:
        try:
            participant = None
            generated_code = None
            code_hash = None

            secret = os.getenv("PARTICIPANT_CODE_SECRET")
            if not secret:
                raise RuntimeError(
                    "PARTICIPANT_CODE_SECRET is not configured."
                )

            if participant_code is not None:
                normalized_code = participant_code.strip().upper()

                if not normalized_code:
                    raise ValueError("Participant code cannot be empty.")

                code_hash = hmac.new(
                    secret.encode("utf-8"),
                    normalized_code.encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()

                participant = (
                    db.query(Participant)
                    .filter(
                        Participant.participant_code_hash == code_hash
                    )
                    .first()
                )

                if participant is None:
                    raise ValueError(
                        "Invalid participant code. Please check your code."
                    )
            else:
                generated_code = (
                    f"MAGI-{uuid.uuid4().hex[:4].upper()}-"
                    f"{uuid.uuid4().hex[:4].upper()}"
                )

                code_hash = hmac.new(
                    secret.encode("utf-8"),
                    generated_code.encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()

                participant = Participant(
                    pseudonym=f"P-{uuid.uuid4().hex[:8].upper()}",
                    participant_code_hash=code_hash,
                )
                db.add(participant)
                db.flush()

            interview_session = InterviewSession(
                participant_id=participant.id,
                guide_id=guide.guide_id,
                guide_version=guide.guide_version,
                status="in_progress",
                historical_retrieval_consent=historical_retrieval_consent,
                research_consent=True,
                research_consent_at=consent_timestamp,
                consent_version=consent_version.strip(),
                audio_consent=audio_consent,
                experimental_condition=experimental_condition,
                study_mode="real_participant",
            )

            db.add(interview_session)
            db.commit()

            return (
                participant.id,
                interview_session.id,
                participant.pseudonym,
                generated_code,
            )

        except Exception:
            db.rollback()
            raise


# EMSAG: 03.11.2026
# Serialize structured assessment fields before storing them in PostgreSQL Text columns.
def _serialize_optional_text(value) -> str | None:
    if value is None:
        return None

    if isinstance(value, str):
        return value

    return json.dumps(value, ensure_ascii=False)


# EMSAG: 03.11.2026
# Store every Judgment Agent assessment as a separate append-only database record.
def session_status(guide) -> str:
    """One status for the database and the JSON record (MAGI-38)."""
    if guide.is_finished():
        # Stopping early must never be counted as a regular completion.
        return "ended_early" if getattr(guide, "ended_early", False) is True else "completed"
    return "paused" if guide.paused else "in_progress"


def _judgment_row(session_id: str, item_id: str, judgment: dict) -> JudgmentAssessment:
    provisional_rating = judgment.get("provisional_rating")

    if isinstance(provisional_rating, dict):
        provisional_rating = provisional_rating.get("value")

    return JudgmentAssessment(
        id=str(uuid.uuid4()),
        session_id=session_id,
        item_record_id=None,
        current_item_id=item_id,
        intent=judgment.get("intent", "unknown"),
        sufficiency=judgment.get("sufficiency", "unknown"),
        provisional_rating=provisional_rating,
        missing_information=_serialize_optional_text(judgment.get("missing_information")),
        evidence_quote=judgment.get("evidence_quote"),
        # EMSAG: 03.11.2026
        # Persist the exact participant turn associated with the latest evidence.
        source_turn_number=judgment.get("source_turn_number"),
        # EMSAG: 03.11.2026
        # Persist earlier supporting evidence separately from the latest response.
        historical_evidence=_serialize_optional_text(judgment.get("historical_evidence")),
        reasoning=judgment.get("reasoning"),
        validation_notes=_serialize_optional_text(judgment.get("validation_notes")),
    )


def save_judgment_assessment(session_id: str, item_id: str, judgment: dict) -> None:
    with SessionLocal() as db:
        try:
            _require_consented_session(db, session_id)
            db.add(_judgment_row(session_id, item_id, judgment))
            db.commit()

        except Exception:
            db.rollback()
            raise


# EMSAG: 03.11.2026
# Preserve proposed, validated and executed navigation outcomes as separate decision records.
def _navigation_row(session_id: str, item_id: str, proposed: dict, validated: dict,
                    executed_next_item_id: str | None) -> NavigationDecision:
    return NavigationDecision(
        id=str(uuid.uuid4()),
        session_id=session_id,
        item_record_id=None,
        current_item_id=item_id,
        proposed_action=proposed.get("action"),
        proposed_next_item_id=proposed.get("next_step"),
        recommended_next_item_id=validated.get("next_step"),
        executed_next_item_id=executed_next_item_id,
        action=validated.get("action", "unknown"),
        reason=validated.get("reason") or proposed.get("reason"),
        validation_status="executed",
    )


def save_navigation_decision(
    session_id: str,
    item_id: str,
    proposed: dict,
    validated: dict,
    executed_next_item_id: str | None,
) -> None:
    with SessionLocal() as db:
        try:
            _require_consented_session(db, session_id)
            db.add(_navigation_row(session_id, item_id, proposed, validated, executed_next_item_id))
            db.commit()

        except Exception:
            db.rollback()
            raise


def _save_turns(db, session_id: str, item_id: str, turns: list[dict]) -> None:
    """Save participant turns using stable IDs so repeated saves update existing rows."""
    for turn_number, turn in enumerate(turns, start=1):
        participant_turn = ParticipantTurn(
            id=_stable_id(session_id, f"turn:{item_id}:{turn_number}"),
            session_id=session_id,
            item_id=item_id,
            turn_number=turn_number,
            question_text=turn.get("prompt", ""),
            participant_response=turn.get("answer", ""),
        )
        db.merge(participant_turn)

def save_session_snapshot(
    session_id: str,
    guide,
    system_events: list[dict],
    metadata: dict | None = None,
    pending: list[tuple[str, dict]] | None = None,
) -> None:
    """Persist the current interview state and the judgments of this reply in one database transaction."""

    with SessionLocal() as db:
        try:
            # V17 (MAGI-37): a running interview must not switch a withdrawn consent back on.
            interview_session = _require_consented_session(db, session_id)

            # Persist research and experimental session metadata.
            metadata_fields = (
                "research_consent",
                "research_consent_at",
                "consent_version",
                "audio_consent",
                "experimental_condition",
                "study_mode",
                "model_name",
                "model_provider",
                "model_temperature",
                "prompt_version",
                "application_version",
            )

            for field in metadata_fields:
                if metadata is not None and field in metadata:
                    value = metadata[field]

                    if field == "research_consent_at" and isinstance(value, str):
                        value = _parse_datetime(value) if value else None

                    setattr(interview_session, field, value)

            interview_session.status = session_status(guide)

            for kind, values in pending or []:
                db.add((_judgment_row if kind == "judgment" else _navigation_row)(session_id, **values))
            db.flush()

            if guide.is_finished() and interview_session.ended_at is None:
                interview_session.ended_at = datetime.now(timezone.utc)

            # EMSAG: 03.11.2026
            # Persist completed item records and link their earlier assessments and navigation decisions.
            for record in guide.records:
                item_id = record["item_id"]
                item_record_id = _stable_id(session_id, f"item:{item_id}")

                rating = record.get("provisional_rating") or {}

                item_record = InterviewItemRecord(
                    id=item_record_id,
                    session_id=session_id,
                    item_id=item_id,
                    criterion_id=record.get("criterion_id"),
                    criterion_code=record.get("criterion_code"),
                    question=record.get("question") or record.get("note") or item_id,
                    status=record.get("status", "unknown"),
                    skip_reason=record.get("skip_reason"),
                    clarifications_used=record.get("clarifications_used", 0),
                    safety_relevant=record.get("safety_relevant", False),
                    provisional_rating=rating.get("value"),
                    rating_scheme=rating.get("scheme"),
                    rating_label=rating.get("label"),
                    closed_at=_parse_datetime(record.get("closed_at")),
                )

                db.merge(item_record)

                # EMSAG: 03.11.2026
                # Flush the item record before assigning its ID to related assessment and navigation rows.
                db.flush()

                # EMSAG: 03.11.2026
                # Link previously stored assessments and navigation decisions to the closed interview item.
                db.query(JudgmentAssessment).filter(
                    JudgmentAssessment.session_id == session_id,
                    JudgmentAssessment.current_item_id == item_id,
                    JudgmentAssessment.item_record_id.is_(None),
                ).update(
                    {"item_record_id": item_record_id},
                    synchronize_session=False,
                )

                db.query(NavigationDecision).filter(
                    NavigationDecision.session_id == session_id,
                    NavigationDecision.current_item_id == item_id,
                    NavigationDecision.item_record_id.is_(None),
                ).update(
                    {"item_record_id": item_record_id},
                    synchronize_session=False,
                )

                _save_turns(
                    db,
                    session_id,
                    item_id,
                    record.get("turns", []),
                )

            # EMSAG: 03.11.2026
            # Persist turns for the currently active item before it is closed.
            current_item = guide.current_question()

            if current_item is not None and guide.item_turns:
                _save_turns(
                    db,
                    session_id,
                    current_item["id"],
                    guide.item_turns,
                )

            # EMSAG: 03.11.2026
            # Persist technical events separately from participant responses.
            for event_number, event in enumerate(system_events, start=1):
                db.merge(SystemEvent(
                    id=_stable_id(session_id, f"event:{event_number}"),
                    session_id=session_id,
                    item_id=event.get("item_id"),
                    kind=event.get("kind", "unknown"),
                    detail=event.get("detail", "")[:500],
                    occurred_at=_parse_datetime(event.get("at")),
                ))

            db.commit()

        except Exception:
            db.rollback()
            raise