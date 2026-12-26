"""
Session lifecycle (MAGI-38): regular end, early end, safety pause, technical pause, failed saving.

Every path is checked in the database and in the JSON record, because both must agree.
All answers are fictional.
"""
import contextlib
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from agents.judgment_agent import JudgmentError, JudgmentResult
from backend.database import recorder_repository, research_data
from backend.database.base import Base
from backend.database.models import InterviewSession, JudgmentAssessment, NavigationDecision, ParticipantTurn, SystemEvent
from backend.session_record import SessionRecorder
from tests import test_diamond_mood as harness

GUIDE = Path(__file__).resolve().parents[1] / "study_content/interviews/diamond_mood_de.yaml"
app = harness.app


@pytest.fixture
def study(tmp_path, monkeypatch):
    """The real app with a real (temporary) database and the real guide; only the model is replaced."""
    engine = create_engine(f"sqlite:///{tmp_path}/test.db", connect_args={"check_same_thread": False})
    event.listen(engine, "connect", lambda connection, _: connection.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False)
    for module in (recorder_repository, research_data):
        monkeypatch.setattr(module, "SessionLocal", factory)
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    case.setUp()
    recorder = SessionRecorder(app.interview, directory=str(tmp_path / "records"), database_enabled=False)
    monkeypatch.setattr(app, "recorder", recorder)
    client = app.app.test_client()

    class Study:
        db, records, guide = factory, tmp_path / "records", app.interview

        def start(self, code=None):
            with contextlib.redirect_stdout(io.StringIO()):
                reply = client.post("/api/interview/session", json={
                    "research_consent": True, "consent_version": "v1", "participant_code": code})
            assert reply.status_code == 200, reply.json
            return reply.json

        def say(self, text, judgment=None):
            result = {"side_effect": judgment} if isinstance(judgment, Exception) else {"return_value": judgment}
            with contextlib.redirect_stdout(io.StringIO()), patch("agents.interview_orchestrator.judge_answer", **result):
                return client.post("/api/chat", json={"text": text, "session_id": recorder.session_id})

        def end(self, **values):
            return client.post("/api/interview/end", json={"session_id": recorder.session_id, **values})

        def status(self):
            """Database status and JSON status; they must be the same."""
            with factory() as db:
                stored = db.get(InterviewSession, recorder.session_id)
                ended = stored.ended_at is not None
                stored = stored.status
            local = json.loads(Path(recorder.file_path).read_text(encoding="utf-8"))
            assert local["status"] == stored
            assert local["finished"] == (stored == "completed")
            assert ended == (stored in ("completed", "ended_early"))
            return stored

        def rows(self, model):
            with factory() as db:
                return db.query(model).filter(model.session_id == recorder.session_id).all()

    study = Study()
    study.recorder = recorder
    study.start()
    yield study
    case.doCleanups()
    engine.dispose()


def answered(text, screen="nein"):
    return JudgmentResult(intent="answer", sufficiency="sufficient", evidence_quote=text, reasoning="stub",
                          source_turn_number=1, screen_answer=screen)


def test_regular_end_is_completed(study):
    assert study.status() == "in_progress"
    study.say("Nein.")
    study.guide._move_to(None)
    study.recorder.save()
    assert study.status() == "completed"


@pytest.mark.parametrize("before", [[], ["Nein."], ["Was meinen Sie damit?"]])
def test_typed_stop_is_not_a_completion(study, before):
    for text in before:
        study.say(text)
    item = study.guide.current_question()["id"]
    reply = study.say("Ich möchte aufhören.").json
    assert reply["finished"] and study.status() == "ended_early"
    last = study.guide.records[-1]
    assert (last["item_id"], last["status"], last["skip_reason"]) == (item, "skipped", "ended_early")
    assert "Ich möchte aufhören." in [turn.participant_response for turn in study.rows(ParticipantTurn)]


def test_button_reports_the_early_end_with_reason_and_choice(study):
    study.say("Nein.")
    assert study.end().json == {"status": "ended_early"} and study.status() == "ended_early"
    for _ in range(2):  # the browser repeats the call when the reply got lost
        assert study.end(reason="Keine Zeit mehr", leave_study=True).status_code == 200
    kinds = [event.kind for event in study.rows(SystemEvent)]
    assert sorted(kinds) == ["end_reason", "ended_early", "left_study"]
    events = {event.kind: event.detail for event in study.rows(SystemEvent)}
    assert events["end_reason"] == "Keine Zeit mehr" and {"ended_early", "left_study"} <= set(events)
    # The page says that the answers stay stored.
    assert len(research_data.build_export(study.records)["sessions"]) == 1


def test_button_after_a_regular_end_keeps_the_completion(study):
    study.guide._move_to(None)
    study.recorder.save()
    assert study.end().json == {"status": "completed"} and study.status() == "completed"


def test_button_of_an_older_window_changes_nothing(study):
    old = study.recorder.session_id
    study.start()
    assert study.end(session_id=old).status_code == 409 and study.status() == "in_progress"


def test_early_end_is_possible_during_a_safety_pause(study):
    study.guide._move_to("D_RECENT_SUICIDALITY")
    assert study.say("Ja").json["paused"] and study.status() == "paused"
    assert study.end().json == {"status": "ended_early"} and study.status() == "ended_early"
    assert "safety_pause" in {event.kind for event in study.rows(SystemEvent)}


@pytest.mark.parametrize("pause", ["technical", "safety"])
def test_an_ended_interview_is_not_paused_any_more(study, pause):
    if pause == "safety":
        study.guide._move_to("D_RECENT_SUICIDALITY")
        study.say("Ja")
    else:
        for _ in range(3):
            study.say("Schwer zu sagen, mal so, mal so.", JudgmentError("down"))
    assert study.status() == "paused"
    study.end()
    assert study.status() == "ended_early"
    assert json.loads(Path(study.recorder.file_path).read_text(encoding="utf-8"))["paused"] is False
    after = study.say("Hallo?").json
    assert after["finished"] and not after["technical_pause"] and not after["paused"]


def test_technical_pause_can_be_continued(study):
    for number in range(3):
        reply = study.say("Ein paar Mal vielleicht, das ist schwer zu sagen.", JudgmentError("down")).json
        assert reply["technical_pause"] is (number == 2) and not reply["paused"]
    assert study.status() == "paused" and "noch einmal" in reply["response"]
    # Still broken: paused again at once, nothing is lost.
    assert study.say("Ein paar Mal.", JudgmentError("down")).json["technical_pause"]
    # Solved: the same question is answered.
    assert study.guide.current_question()["id"] == "M_ELEVATED"
    assert not study.say("Nein.").json["technical_pause"]
    assert study.guide.current_question()["id"] == "M_EXPANSIVE" and study.status() == "in_progress"


def test_failed_saving_keeps_the_question_open(study, monkeypatch):
    save = recorder_repository.save_session_snapshot
    monkeypatch.setattr("backend.session_record.save_session_snapshot",
                        lambda **_: (_ for _ in ()).throw(OSError("database down")))
    text = "Nein, so eine Zeit hatte ich nie."
    for _ in range(2):
        reply = study.say(text, answered(text))
        assert reply.status_code == 503 and reply.json["retry"] and "noch einmal" in reply.json["error"]
        assert study.guide.current_question()["id"] == "M_ELEVATED"
        assert study.guide.item_turns == [] and study.guide.records == []
    monkeypatch.setattr("backend.session_record.save_session_snapshot", save)
    assert study.say(text, answered(text)).status_code == 200
    assert study.guide.current_question()["id"] == "M_EXPANSIVE"
    # One answer, one judgment and one step: nothing twice, nothing under the wrong question.
    assert [turn.item_id for turn in study.rows(ParticipantTurn)] == ["M_ELEVATED"]
    assert [row.current_item_id for row in study.rows(JudgmentAssessment)] == ["M_ELEVATED"]
    assert [row.executed_next_item_id for row in study.rows(NavigationDecision)] == ["M_EXPANSIVE"]


def test_failed_saving_never_hides_the_help_notice(study, monkeypatch):
    study.guide._move_to("D_RECENT_SUICIDALITY")
    monkeypatch.setattr("backend.session_record.save_session_snapshot",
                        lambda **_: (_ for _ in ()).throw(OSError("database down")))
    reply = study.say("Nein, nie.")
    assert reply.status_code == 200 and reply.json["paused"]
    assert study.guide.safety_pause_message in reply.json["response"]
    assert study.guide.current_question()["id"] == "D_RECENT_SUICIDALITY"
    assert [turn["answer"] for turn in study.guide.item_turns] == ["Nein, nie."]


@pytest.mark.parametrize("part", ["file", "lock"])
def test_local_copy_may_fail_when_the_database_has_the_answer(study, monkeypatch, part):
    def fail(*_):
        raise RuntimeError("disk full or database busy")
    if part == "file":
        monkeypatch.setattr(study.recorder, "_write_file", fail)
    else:
        monkeypatch.setattr("backend.session_record.locked_session", fail)
    text = "Nein, so eine Zeit hatte ich nie."
    assert study.say(text, answered(text)).status_code == 200
    assert len(study.rows(JudgmentAssessment)) == len(study.rows(NavigationDecision)) == 1
    assert study.guide.current_question()["id"] == "M_EXPANSIVE"
    assert [turn.item_id for turn in study.rows(ParticipantTurn)] == ["M_ELEVATED"]


def test_reply_after_a_withdrawal_is_refused_with_an_explanation(study):
    research_data.withdraw_consent(study.records.parent / "audit.jsonl", pseudonym=study.recorder.pseudonym)
    reply = study.say("Nein.")
    assert reply.status_code == 409 and "Einwilligung" in reply.json["error"] and "retry" not in reply.json
    assert study.guide.records == []


def test_early_end_is_not_used_as_history(study):
    from backend.database import diagnosis_repository
    code = study.recorder.generated_participant_code
    study.say("Nein.")
    study.end()
    with patch.object(diagnosis_repository, "SessionLocal", study.db):
        study.start(code)
        history = diagnosis_repository.DiagnosisEvidenceRepository()
        with study.db() as db:
            db.get(InterviewSession, study.recorder.session_id).historical_retrieval_consent = True
            db.commit()
        assert history.get_authorized_historical_session_ids(study.recorder.session_id) == []
