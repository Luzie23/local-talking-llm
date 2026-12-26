"""
RESEARCH DATA: EXPORT, WITHDRAWAL, DELETION (MAGI-37)
=====================================================
Works on the research database and on the local JSON copies in session_records/.
The chatbot does not need this module; scripts/research_data.py is its command line.

Export      JSON with everything stored per session, CSV with numbers only.
Withdrawal  keeps the data but blocks every further use and export.
Deletion    removes the participant, all dependent rows and the local JSON copies.

Copies outside this computer's database and session_records/ (earlier exports,
backups, Drive, e-mail) cannot be found or removed from here.
"""
import csv
import hashlib
import hmac
import json
import os
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from backend.database.connection import SessionLocal
from backend.database.recorder_repository import without_credentials
from backend.database.models import (
    InterviewItemRecord,
    InterviewSession,
    JudgmentAssessment,
    NavigationDecision,
    Participant,
    ParticipantTurn,
    SystemEvent,
)

EXPORT_SCHEMA = "magi-research-export"
EXPORT_SCHEMA_VERSION = "1.0"
SIMULATION_MODES = ("patient_simulation", "researcher_test")

# Children first, so the order also works where the database does not cascade.
_SESSION_TABLES = {
    "navigation_decisions": (NavigationDecision, "decided_at"),
    "judgment_assessments": (JudgmentAssessment, "assessed_at"),
    "participant_turns": (ParticipantTurn, "recorded_at"),
    "item_records": (InterviewItemRecord, "closed_at"),
    "system_events": (SystemEvent, "occurred_at"),
}
_CSV_FIELDS = (
    "data_kind", "session_id", "pseudonym", "guide_id", "guide_version", "application_version",
    "model_provider", "model_name", "model_temperature", "experimental_condition", "status",
    "started_at", "ended_at", "duration_seconds", "participant_turns", "participant_words",
    "items_answered", "items_skipped", "clarifications_used", "judgments", "navigation_decisions",
    "safety_pauses",
)


def _plain(value):
    if isinstance(value, datetime):
        # SQLite returns naive values; everything is stored in UTC.
        value = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    return value.isoformat() if isinstance(value, date) else value


def _row(entity, leave_out=()) -> dict:
    return {column.name: _plain(getattr(entity, column.name))
            for column in entity.__table__.columns if column.name not in leave_out}


def _record_files(directory) -> list[Path]:
    return sorted([*Path(directory).glob("*.json"), *Path(directory).glob("*.json.tmp")])


def _local_records(directory) -> tuple[list[tuple[Path, dict]], list[Path]]:
    """Readable JSON session records and the files that cannot be read."""
    records, unreadable = [], []
    for path in _record_files(directory):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            records.append((path, data))
        else:
            unreadable.append(path)
    return records, unreadable


# Only these fields of a system event leave the project; anything else is dropped.
_EVENT_FIELDS = {"id", "session_id", "item_id", "kind", "detail", "at", "occurred_at"}


def _clean_events(record: dict | None) -> None:
    """Events stored by older versions can still quote credentials from provider errors."""
    if record and "system_events" in record:
        events = record["system_events"]
        record["system_events"] = [
            {key: without_credentials(value) if isinstance(value, str) else value
             for key, value in event.items()
             if key in _EVENT_FIELDS and (value is None or isinstance(value, (str, int, float)))}
            for event in (events if isinstance(events, list) else []) if isinstance(event, dict)
        ]


def _words(texts) -> int:
    return sum(len((text or "").split()) for text in texts)


def build_export(records_dir, pseudonym: str | None = None) -> dict:
    """Collect all consented sessions; simulations are kept in a separate list."""
    if pseudonym is not None and not pseudonym.strip():
        raise ValueError("The pseudonym is empty. Leave it out to export everyone.")
    local, unreadable = _local_records(records_dir)
    by_session = {data["session_id"]: data for _, data in local if data.get("session_id")}
    sessions, withdrawn = [], 0

    with SessionLocal() as db:
        query = db.query(InterviewSession, Participant).join(
            Participant, InterviewSession.participant_id == Participant.id)
        if pseudonym:
            query = query.filter(Participant.pseudonym == pseudonym)
        for session, participant in query.order_by(InterviewSession.started_at, InterviewSession.id):
            if session.research_consent is not True:
                withdrawn += 1
                continue
            entry = {
                "data_kind": session.study_mode or "unknown",
                "pseudonym": participant.pseudonym,
                "session": _row(session),
            }
            for name, (model, order) in _SESSION_TABLES.items():
                rows = db.query(model).filter(model.session_id == session.id).order_by(
                    getattr(model, order), model.id)
                entry[name] = [_row(row) for row in rows]
            # Screen answers and printed decisions are only kept in the JSON record.
            entry["local_record"] = by_session.get(session.id)
            sessions.append(entry)

    simulations = [] if pseudonym else [
        {"data_kind": data["metadata"]["study_mode"], "record_id": path.stem, "local_record": data}
        for path, data in local
        if not data.get("session_id") and (data.get("metadata") or {}).get("study_mode") in SIMULATION_MODES
    ]
    for entry in sessions:
        _clean_events(entry)
        _clean_events(entry["local_record"])
    for entry in simulations:
        _clean_events(entry["local_record"])
    content = {"sessions": sessions, "simulations": simulations}
    # The same data always gives the same checksum, whatever the export time.
    checksum = hashlib.sha256(
        json.dumps(content, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "schema": EXPORT_SCHEMA,
        "schema_version": EXPORT_SCHEMA_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "content_sha256": checksum,
        "notice": ("Pseudonymised research data, not anonymous: free-text answers can identify a person. "
                   "Not a diagnosis. Evaluator results are not stored by this version."),
        "counts": {
            "sessions": len(sessions),
            "simulations": len(simulations),
            "sessions_without_consent_left_out": withdrawn,
            "unreadable_local_files": len(unreadable),
        },
        **content,
    }


def measurement_rows(export: dict) -> list[dict]:
    """One numeric row per real session, without any free text."""
    rows = []
    for entry in export["sessions"]:
        session, items = entry["session"], entry["item_records"]
        duration = None
        if session["started_at"] and session["ended_at"]:
            duration = round((datetime.fromisoformat(session["ended_at"])
                              - datetime.fromisoformat(session["started_at"])).total_seconds())
        rows.append({
            **{field: session.get(field) for field in _CSV_FIELDS},
            "data_kind": entry["data_kind"],
            "session_id": session["id"],
            "pseudonym": entry["pseudonym"],
            "duration_seconds": duration,
            "participant_turns": len(entry["participant_turns"]),
            "participant_words": _words(turn["participant_response"] for turn in entry["participant_turns"]),
            "items_answered": sum(item["status"] == "answered" for item in items),
            "items_skipped": sum(item["status"] == "skipped" for item in items),
            "clarifications_used": sum(item["clarifications_used"] for item in items),
            "judgments": len(entry["judgment_assessments"]),
            "navigation_decisions": len(entry["navigation_decisions"]),
            "safety_pauses": sum(event["kind"] == "safety_pause" for event in entry["system_events"]),
        })
    return rows


def write_export(directory, records_dir, pseudonym: str | None = None) -> dict:
    """Write export.json and measurements.csv into a new folder and return the JSON content."""
    export = build_export(records_dir, pseudonym)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "export.json").write_text(
        json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(directory / "measurements.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(measurement_rows(export))
    return export


def _find(db, pseudonym: str | None, participant_code: str | None) -> Participant:
    if bool(pseudonym) == bool(participant_code):
        raise ValueError("Give either a pseudonym or a participant code.")
    query = db.query(Participant)
    if pseudonym:
        participant = query.filter(Participant.pseudonym == pseudonym.strip()).one_or_none()
    else:
        secret = os.getenv("PARTICIPANT_CODE_SECRET")
        if not secret:
            raise RuntimeError("PARTICIPANT_CODE_SECRET is not configured.")
        digest = hmac.new(secret.encode("utf-8"), participant_code.strip().upper().encode("utf-8"),
                          hashlib.sha256).hexdigest()
        participant = query.filter(Participant.participant_code_hash == digest).one_or_none()
    if participant is None:
        raise LookupError("No participant found.")
    return participant


def _audit(audit_file, action: str, counts: dict) -> str:
    """Log that something was done, without pseudonym, code or session IDs."""
    receipt = str(uuid.uuid4())
    audit_file = Path(audit_file)
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_file, "a", encoding="utf-8") as file:
        file.write(json.dumps({
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "action": action, "receipt": receipt, "counts": counts,
        }) + "\n")
    return receipt


def _without_participant(records_dir) -> list[str]:
    """Records made without a database name nobody, so a person has to check them."""
    return [path.name for path, data in _local_records(records_dir)[0]
            if not data.get("session_id") and not data.get("pseudonym")]


def _scope(db, participant: Participant, records_dir) -> tuple[list[str], dict, list[Path], list[str]]:
    """Session IDs, row counts, local JSON copies and unreadable files without a known owner."""
    ids = [row for (row,) in db.query(InterviewSession.id).filter(
        InterviewSession.participant_id == participant.id)]
    counts = {name: db.query(model).filter(model.session_id.in_(ids)).count()
              for name, (model, _) in _SESSION_TABLES.items()}
    local, unreadable = _local_records(records_dir)
    files = [path for path, data in local
             if data.get("session_id") in ids or data.get("pseudonym") == participant.pseudonym]
    # The session ID in the file name counts too, whatever the content looks like.
    files += [path for path in [*(path for path, _ in local), *unreadable]
              if path not in files and any(session_id in path.name for session_id in ids)]
    known = {row for (row,) in db.query(InterviewSession.id)}
    # Records without any owner field are as unclear as damaged ones.
    ownerless = [path for path, data in local if not {"session_id", "pseudonym"} & set(data)]
    unclear = [path.name for path in [*unreadable, *ownerless]
               if path not in files and not any(session_id in path.name for session_id in known)]
    return ids, {**counts, "sessions": len(ids), "participants": 1, "local_files": len(files)}, files, unclear


def preview(records_dir, *, pseudonym=None, participant_code=None) -> dict:
    """Show what a deletion would remove. Changes nothing."""
    with SessionLocal() as db:
        _, counts, _, unclear = _scope(db, _find(db, pseudonym, participant_code), records_dir)
    return {"counts": counts, "files_that_stop_the_deletion": unclear,
            "files_without_participant": _without_participant(records_dir)}


def withdraw_consent(audit_file, *, pseudonym=None, participant_code=None) -> dict:
    """Keep the data but stop every further use: no export, no reuse, no more saving."""
    with SessionLocal() as db:
        participant = _find(db, pseudonym, participant_code)
        changed = db.query(InterviewSession).filter(
            InterviewSession.participant_id == participant.id,
        ).update({"research_consent": False, "historical_retrieval_consent": False, "audio_consent": False},
                 synchronize_session=False)
        db.commit()
    counts = {"sessions": changed}
    return {"receipt": _audit(audit_file, "withdraw", counts), "counts": counts}


def delete_participant(records_dir, audit_file, *, pseudonym=None, participant_code=None) -> dict:
    """Remove one participant completely and return counts plus a receipt number.

    Local files go first: if the database step fails, the participant still exists
    there and the same command can simply be repeated.
    """
    with SessionLocal() as db:
        participant = _find(db, pseudonym, participant_code)
        ids, counts, files, unclear = _scope(db, participant, records_dir)
        if unclear:
            raise RuntimeError("These damaged or unlabelled files may belong to this person. Check and remove them by hand, "
                               f"then repeat the command: {', '.join(unclear)}")
        for path in files:
            path.unlink(missing_ok=True)
        try:
            for model, _ in _SESSION_TABLES.values():
                db.query(model).filter(model.session_id.in_(ids)).delete(synchronize_session=False)
            db.query(InterviewSession).filter(InterviewSession.id.in_(ids)).delete(synchronize_session=False)
            db.query(Participant).filter(Participant.id == participant.id).delete(synchronize_session=False)
            db.commit()
        except Exception:
            db.rollback()
            raise
    # An interview that was still running may have written once more in between. From here on
    # it cannot: the recorder removes its file when the session no longer exists.
    for path in _record_files(records_dir):
        if any(session_id in path.name for session_id in ids):
            path.unlink(missing_ok=True)
    return {"receipt": _audit(audit_file, "delete", counts), "counts": counts,
            "files_without_participant": _without_participant(records_dir)}
