"""MAGI-37: export, withdrawal and deletion, with synthetic data in a throwaway database."""
import csv
import json
import os
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("PARTICIPANT_CODE_SECRET", "synthetic-test-only")

from backend.database import diagnosis_repository, recorder_repository, research_data
from backend.database.base import Base
from backend.database.models import (
    InterviewItemRecord, InterviewSession, JudgmentAssessment, NavigationDecision, Participant,
    ParticipantTurn, SystemEvent,
)
from backend.session_record import SessionRecorder
from scripts import research_data as command

MODELS = (Participant, InterviewSession, InterviewItemRecord, ParticipantTurn, JudgmentAssessment,
          NavigationDecision, SystemEvent)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    event.listen(engine, "connect", lambda connection, _: connection.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False)
    for module in (recorder_repository, research_data, diagnosis_repository):
        monkeypatch.setattr(module, "SessionLocal", factory)
    records = tmp_path / "session_records"
    records.mkdir()
    yield SimpleNamespace(db=factory, records=records, audit=tmp_path / "logs" / "audit.jsonl", tmp=tmp_path)
    engine.dispose()


def guide_stub(finished=True):
    item = {"item_id": "M_ELEVATED", "question": "Frage?", "status": "answered", "clarifications_used": 1,
            "screen_answer": "ja", "turns": [{"prompt": "Frage?", "answer": "Geheime Antwort eins"}]}
    return SimpleNamespace(guide_id="g", guide_version="1", content_source="", records=[item], item_turns=[],
                           paused=False, safety_paused=False, is_finished=lambda: finished,
                           current_question=lambda: None)


def interview(lab, code=None):
    recorder = SessionRecorder.__new__(SessionRecorder)
    recorder.guide, recorder.directory, recorder.enabled = guide_stub(), str(lab.records), True
    recorder.database_enabled = True
    recorder.start(participant_code=code, research_consent=True, consent_version="v1",
                   historical_retrieval_consent=True, study_mode="real_participant")
    recorder_repository.save_judgment_assessment(
        recorder.session_id, "M_ELEVATED", {"intent": "answer", "sufficiency": "sufficient", "evidence_quote": "Geheime"})
    recorder_repository.save_navigation_decision(
        recorder.session_id, "M_ELEVATED", {"action": "advance"}, {"action": "advance"}, "M_EXPANSIVE")
    recorder.log_system_event("M_ELEVATED", "safety_pause", "Grund mit Angaben")
    recorder.save()
    return recorder


def total(lab):
    with lab.db() as db:
        return {model.__tablename__: db.query(model).count() for model in MODELS}


def test_export_is_complete_reproducible_and_free_of_secrets(lab):
    recorder = interview(lab)
    (lab.records / "sim.json").write_text(json.dumps({"session_id": None, "metadata": {"study_mode": "patient_simulation"}}))
    (lab.records / "old.json").write_text(json.dumps({"items": []}))
    (lab.records / "broken.json").write_text("{")
    first = research_data.write_export(lab.tmp / "a", lab.records)
    second = research_data.write_export(lab.tmp / "b", lab.records)
    assert first["content_sha256"] == second["content_sha256"]
    assert (first["schema"], first["schema_version"]) == ("magi-research-export", "1.0")
    entry, = first["sessions"]
    assert entry["session"]["id"] == recorder.session_id and entry["data_kind"] == "real_participant"
    for name in research_data._SESSION_TABLES:
        assert len(entry[name]) == 1, name
    assert entry["local_record"]["items"][0]["screen_answer"] == "ja"
    assert [s["data_kind"] for s in first["simulations"]] == ["patient_simulation"]
    assert first["counts"]["unreadable_local_files"] == 1
    text = (lab.tmp / "a" / "export.json").read_text(encoding="utf-8")
    for secret in ("participant_code_hash", recorder.generated_participant_code, os.environ["PARTICIPANT_CODE_SECRET"]):
        assert secret not in text


def test_csv_holds_numbers_and_no_answers(lab):
    interview(lab)
    research_data.write_export(lab.tmp / "a", lab.records)
    text = (lab.tmp / "a" / "measurements.csv").read_text(encoding="utf-8")
    row, = csv.DictReader(text.splitlines())
    assert "Geheime" not in text
    assert (row["participant_turns"], row["participant_words"], row["safety_pauses"]) == ("1", "3", "1")
    assert int(row["duration_seconds"]) >= 0


def test_an_existing_export_is_never_overwritten(lab):
    (lab.tmp / "a").mkdir()
    with pytest.raises(FileExistsError):
        research_data.write_export(lab.tmp / "a", lab.records)


def test_deletion_removes_every_trace_of_one_participant_only(lab):
    first = interview(lab)
    interview(lab, code=first.generated_participant_code)
    other = interview(lab)
    result = research_data.delete_participant(lab.records, lab.audit, pseudonym=first.pseudonym)
    assert result["counts"]["sessions"] == 2 and result["counts"]["local_files"] == 2
    assert set(total(lab).values()) == {1}
    assert [str(path) for path in lab.records.iterdir()] == [other.file_path]
    with lab.db() as db:
        assert db.query(SystemEvent).one().session_id == other.session_id
    log = lab.audit.read_text()
    assert result["receipt"] in log
    assert first.pseudonym not in log and first.session_id not in log


def test_deletion_by_code_and_repeat(lab):
    recorder = interview(lab)
    code = recorder.generated_participant_code.lower()
    research_data.delete_participant(lab.records, lab.audit, participant_code=code)
    assert set(total(lab).values()) == {0}
    with pytest.raises(LookupError):
        research_data.delete_participant(lab.records, lab.audit, participant_code=code)


def test_failed_database_step_can_be_repeated(lab, monkeypatch):
    recorder = interview(lab)
    before = total(lab)
    with monkeypatch.context() as patch:
        patch.setattr("sqlalchemy.orm.Session.commit", lambda self: (_ for _ in ()).throw(RuntimeError("down")))
        with pytest.raises(RuntimeError):
            research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    assert total(lab) == before and not lab.audit.exists()
    research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    assert set(total(lab).values()) == {0}


@pytest.mark.parametrize("action", ["delete", "withdraw"])
def test_running_interview_cannot_bring_data_back(lab, action):
    recorder = interview(lab)
    if action == "delete":
        research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    else:
        research_data.withdraw_consent(lab.audit, pseudonym=recorder.pseudonym)
        os.remove(recorder.file_path)
    with pytest.raises(recorder_repository.SessionUnavailableError):
        recorder.save()
    assert not os.path.exists(recorder.file_path)


@pytest.mark.parametrize("before", ["nothing", "delete", "withdraw"])
def test_database_failure_never_writes_a_local_file(lab, monkeypatch, before):
    recorder = interview(lab)
    if before == "delete":
        research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    elif before == "withdraw":
        research_data.withdraw_consent(lab.audit, pseudonym=recorder.pseudonym)
    recorder.log_system_event(None, "later", "Nachtrag")
    with monkeypatch.context() as patch:
        patch.setattr("backend.session_record.save_session_snapshot",
                      lambda **_: (_ for _ in ()).throw(OSError("database down")))
        with pytest.raises(OSError):
            recorder.save()
    assert not any("Nachtrag" in path.read_text(encoding="utf-8") for path in lab.records.iterdir())
    if before == "nothing":  # nothing is lost: the next save writes everything
        recorder.save()
        with open(recorder.file_path, encoding="utf-8") as file:
            assert "Nachtrag" in file.read()


@pytest.mark.parametrize("action", ["delete", "withdraw"])
def test_deletion_or_withdrawal_between_database_and_file(lab, monkeypatch, action):
    recorder = interview(lab)
    recorder.log_system_event(None, "later", "Nachtrag")
    save = recorder_repository.save_session_snapshot

    def interrupted(**values):
        save(**values)
        if action == "delete":
            research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
        else:
            research_data.withdraw_consent(lab.audit, pseudonym=recorder.pseudonym)

    monkeypatch.setattr("backend.session_record.save_session_snapshot", interrupted)
    with pytest.raises(recorder_repository.SessionUnavailableError):
        recorder.save()
    assert not any("Nachtrag" in path.read_text(encoding="utf-8") for path in lab.records.iterdir())
    if action == "delete":
        assert list(lab.records.iterdir()) == [] and set(total(lab).values()) == {0}


def test_unlabelled_file_stops_the_deletion_and_other_files_are_never_touched(lab):
    recorder = interview(lab)
    note = lab.records / f"{recorder.session_id}.json.bak"
    note.write_text("x")
    unlabelled = lab.records / "old.json"
    unlabelled.write_text('{"answers": ["synthetisch"]}')
    with pytest.raises(RuntimeError, match="old.json"):
        research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    # A record made without a database names nobody: it is reported, not blocked on.
    unlabelled.write_text('{"session_id": null, "answers": ["synthetisch"]}')
    result = research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    assert result["files_without_participant"] == ["old.json"]
    assert {path.name for path in lab.records.iterdir()} == {note.name, "old.json"}


def test_readable_file_without_owner_fields_is_found_by_its_name(lab):
    recorder = interview(lab)
    with open(recorder.file_path, "w", encoding="utf-8") as file:
        json.dump({"answers": ["synthetisch"]}, file)
    research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    assert list(lab.records.iterdir()) == []


def test_audio_consent_is_read_from_the_database(lab):
    recorder = interview(lab)
    with lab.db() as db:
        db.get(InterviewSession, recorder.session_id).audio_consent = True
        db.commit()
    recorder.metadata["audio_consent"] = True
    assert recorder.audio_allowed()
    research_data.withdraw_consent(lab.audit, pseudonym=recorder.pseudonym)
    assert not recorder.audio_allowed()


def test_history_needs_the_participants_consent_when_it_is_loaded(lab):
    first = interview(lab)
    again = interview(lab, code=first.generated_participant_code)
    history = diagnosis_repository.DiagnosisEvidenceRepository()
    assert len(history.load_session_evidence(again.session_id, [first.session_id])) == 2
    with lab.db() as db:
        db.get(InterviewSession, again.session_id).historical_retrieval_consent = False
        db.commit()
    with pytest.raises(ValueError):
        history.load_session_evidence(again.session_id, [first.session_id])


def test_withdrawal_keeps_data_but_stops_its_use(lab):
    first = interview(lab)
    again = interview(lab, code=first.generated_participant_code)
    history = diagnosis_repository.DiagnosisEvidenceRepository()
    assert history.get_authorized_historical_session_ids(again.session_id) == [first.session_id]
    research_data.withdraw_consent(lab.audit, pseudonym=first.pseudonym)
    export = research_data.build_export(lab.records)
    assert export["sessions"] == [] and export["simulations"] == []
    assert export["counts"]["sessions_without_consent_left_out"] == 2
    assert total(lab)["interview_sessions"] == 2
    later = interview(lab, code=first.generated_participant_code)
    assert history.get_authorized_historical_session_ids(later.session_id) == []


def test_command_line_previews_before_deleting(lab, capsys):
    recorder = interview(lab)
    base = ["--records-dir", str(lab.records), "--audit-file", str(lab.audit), "delete", "--pseudonym", recorder.pseudonym]
    assert command.main(base) == 0
    assert "Preview only" in capsys.readouterr().out and total(lab)["participants"] == 1
    assert command.main([*base, "--confirm"]) == 0
    assert "Not removed from here" in capsys.readouterr().out and total(lab)["participants"] == 0
    assert command.main([*base, "--confirm"]) == 1


@pytest.mark.parametrize("action", ["delete", "withdraw"])
def test_no_single_write_works_after_withdrawal_or_deletion(lab, action):
    recorder = interview(lab)
    if action == "delete":
        research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    else:
        research_data.withdraw_consent(lab.audit, pseudonym=recorder.pseudonym)
    before = total(lab)
    with pytest.raises(recorder_repository.SessionUnavailableError):
        recorder_repository.save_judgment_assessment(recorder.session_id, "A", {})
    with pytest.raises(recorder_repository.SessionUnavailableError):
        recorder_repository.save_navigation_decision(recorder.session_id, "A", {}, {}, None)
    assert total(lab) == before


def test_evidence_list_from_before_a_withdrawal_is_refused(lab):
    first = interview(lab)
    again = interview(lab, code=first.generated_participant_code)
    history = diagnosis_repository.DiagnosisEvidenceRepository()
    ids = history.get_authorized_historical_session_ids(again.session_id)
    with lab.db() as db:
        db.get(InterviewSession, first.session_id).research_consent = False
        db.commit()
    with pytest.raises(ValueError):
        history.load_session_evidence(again.session_id, ids)
    research_data.withdraw_consent(lab.audit, pseudonym=first.pseudonym)
    with pytest.raises(ValueError):
        history.load_session_evidence(again.session_id)


def test_damaged_file_is_deleted_by_its_name(lab):
    recorder = interview(lab)
    with open(recorder.file_path, "w", encoding="utf-8") as file:
        file.write('{"items": [{"answer": "Geheime Ant')
    research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    assert list(lab.records.iterdir()) == []


def test_damaged_file_without_owner_stops_the_deletion(lab):
    recorder = interview(lab)
    (lab.records / "old.json").write_text("{")
    with pytest.raises(RuntimeError, match="old.json"):
        research_data.delete_participant(lab.records, lab.audit, pseudonym=recorder.pseudonym)
    assert total(lab)["participants"] == 1 and os.path.exists(recorder.file_path)


def test_two_starts_in_one_second_get_two_files(lab):
    assert interview(lab).file_path != interview(lab).file_path


def test_empty_pseudonym_never_exports_everyone(lab):
    interview(lab)
    for empty in ("", "  "):
        with pytest.raises(ValueError):
            research_data.write_export(lab.tmp / "a", lab.records, empty)
    assert not (lab.tmp / "a").exists()


def test_credentials_in_provider_errors_are_not_stored(lab):
    recorder = interview(lab)
    recorder.log_system_event(None, "judgment_failure", "ValueError('API_KEY=TEST_SECRET', \"token: 'abc123'\", 'Authorization: Basic TEST_SECRET')")
    recorder.save()
    text = json.dumps(research_data.build_export(lab.records))
    assert "TEST_SECRET" not in text and "abc123" not in text and "judgment_failure" in text
    # An event from an older version, stored before the filter existed.
    (lab.records / "simulation.json").write_text(json.dumps({
        "session_id": None, "metadata": {"study_mode": "patient_simulation"},
        "system_events": [None, {"detail": "Authorization: Bearer OLD_SECRET"}, {"detail": "Authorization: Token OLD_SECRET"},
                          {"detail": 'Authorization: Digest username="X", response="OLD_SECRET"'},
                          {"detail": "https://demo:OLD_SECRET@example.invalid"}, {"extra": {"token": "OLD_SECRET"}}]}))
    with lab.db() as db:
        db.query(SystemEvent).filter(SystemEvent.session_id == recorder.session_id).first().detail = "token=OLD_SECRET"
        db.commit()
    export = research_data.build_export(lab.records)
    assert len(export["simulations"]) == 1 and "OLD_SECRET" not in json.dumps(export)


def test_damaged_event_list_does_not_stop_the_export(lab):
    (lab.records / "simulation.json").write_text(json.dumps({
        "session_id": None, "metadata": {"study_mode": "patient_simulation"}, "system_events": 1}))
    assert research_data.build_export(lab.records)["simulations"][0]["local_record"]["system_events"] == []


def test_export_keeps_the_fields_of_current_events(lab):
    recorder = interview(lab)
    recorder.log_system_event("A", "note", "Hinweis")
    recorder.save()
    session = research_data.build_export(lab.records)["sessions"][0]
    for events in (session["system_events"], session["local_record"]["system_events"]):
        event = next(event for event in events if event["kind"] == "note")
        assert event["item_id"] == "A" and event["detail"] == "Hinweis" and {"at", "occurred_at"} & set(event)
