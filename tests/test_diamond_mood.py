"""Exercise the default DIAMOND-G guide through the Flask endpoints."""
import base64
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda
import numpy as np
from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import app
import llm_provider
from backend.database.base import Base
from backend.database.connection import SessionLocal
from backend.database.models import InterviewSession, ParticipantTurn, SystemEvent
from backend.agents.diagnosis_agent import BranchProposal
from interview_guide import InterviewGuide
from session_record import SessionRecorder
from speech import encode_wav_base64


def scripted_response(prompt):
    text = prompt.to_string()
    if "You are the Judgment Agent" in text:
        answer = text.rsplit("Participant: <<<", 1)[-1].split(">>>", 1)[0]
        if answer == "Ich weiß es nicht.":
            return json.dumps({
                "intent": "cannot_answer", "sufficiency": "insufficient", "reasoning": "Prepared uncertainty.",
            })
        if answer == "Nein, im letzten Monat gar nicht.":
            return json.dumps({
                "intent": "answer", "sufficiency": "sufficient", "screen_answer": "nein",
                "evidence_quote": answer, "reasoning": "Prepared negative answer about the current period.",
            })
        return json.dumps({
            "intent": "answer",
            "sufficiency": "sufficient",
            "reasoning": "Prepared test answer.",
        })
    if "longitudinal Evidence Analysis Agent" in text:
        raise AssertionError("The interview must not call the longitudinal analysis model")
    return "FEEDBACK: Danke für Ihre Antwort.\nFOLLOWUP: NONE"


class TestDiamondMood(unittest.TestCase):
    guide_filename = str(Path(__file__).parent / "fixtures" / "diamond_v11.yaml")
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        engine = create_engine(f"sqlite:///{Path(temporary) / 'test.sqlite3'}")
        self.addCleanup(engine.dispose)
        original_bind = SessionLocal.kw["bind"]
        SessionLocal.configure(bind=engine)
        self.addCleanup(SessionLocal.configure, bind=original_bind)
        Base.metadata.create_all(engine)
        self.enterContext(patch.dict(os.environ, {"PARTICIPANT_CODE_SECRET": "test-only"}))

        self.guide = InterviewGuide(self.guide_filename)
        self.assertEqual(self.guide.guide_id, "diamond_mood_de")
        self.recorder = SessionRecorder(self.guide, directory=temporary)
        self.recorder.database_enabled = True
        model = RunnableLambda(scripted_response)
        self.enterContext(patch.multiple(
            app, interview=self.guide, recorder=self.recorder, llm=model,
            chain_with_history=llm_provider.build_chain(model),
        ))
        self.client = app.app.test_client()

    def start(self):
        preview = self.client.get("/api/interview/start").get_json()
        self.assertIn(self.guide.opening_question["text"], preview["message"])
        response = self.client.post(
            "/api/interview/session",
            json={
                "research_consent": True,
                "consent_version": "test-v1",
                "audio_consent": False,
                "historical_retrieval_consent": False,
                "experimental_condition": "standard",
            }
        )
        self.assertEqual(response.status_code, 200, response.get_json())

    def answer(self, message):
        response = self.client.post("/api/chat", json={"text": message, "session_id": app.recorder.session_id})
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()

    def current(self):
        return self.guide.current_question()["id"]

    def answer_until(self, target, message="Testantwort."):
        for _ in self.guide.questions:
            if self.current() == target:
                return
            self.answer("Ja" if self.guide.current_question()["binary_screen"] else message)
        self.fail(f"Did not reach {target}")

    def test_negative_screening_completes_and_records_source(self):
        self.assertEqual(self.client.post("/api/chat", json={"text": "Nein"}).status_code, 409)
        self.start()
        for item_id in ("M_ELEVATED", "M_EXPANSIVE", "M_IRRITABLE", "D_LOW_MOOD", "D_LOSS_INTEREST"):
            self.assertEqual(self.current(), item_id)
            response = self.answer("Nein.")
        self.assertTrue(response["finished"])
        self.assertFalse(response["paused"])
        record = json.loads(Path(self.recorder.file_path).read_text(encoding="utf-8"))
        self.assertEqual(record["items"][0]["source_page"], 36)
        self.assertEqual(
            [item["routed_to"] for item in record["items"] if item["status"] == "gate"],
            ["D_LOW_MOOD", "M_EPISODE_REVIEW"],
        )
        self.assertEqual(
            [item["item_id"] for item in record["items"] if item["status"] == "not_asked"],
            ["M_EPISODE_REVIEW", "D_EPISODE_REVIEW", "BIPOLAR_I_REVIEW",
             "BIPOLAR_II_REVIEW", "MAJOR_DEPRESSION_REVIEW"],
        )
        self.assertTrue(all("provisional_rating" not in item for item in record["items"]))
        with SessionLocal() as db:
            session = db.get(InterviewSession, self.recorder.session_id)
            self.assertEqual(session.status, "completed")
            self.assertEqual(session.guide_id, "diamond_mood_de")
            self.assertEqual(session.guide_version, self.guide.guide_version)
            self.assertEqual(db.query(ParticipantTurn).filter_by(session_id=session.id).count(), 5)

    def test_mania_current_and_past_blocks_are_separate(self):
        self.start()
        for text in ("Ja", "Nein", "Nein", "Ja"):
            self.answer(text)
        self.assertEqual(self.current(), "M_RECENT_DESCRIBE")
        self.answer_until("M_RECENT_SLEEP")
        self.answer("Ich habe in dieser Phase vier Stunden pro Nacht geschlafen.")
        self.answer_until("M_PAST")
        self.answer("Ja")
        self.assertEqual(self.current(), "M_PREVIOUS_DESCRIBE")
        self.answer_until("M_PREVIOUS_SLEEP")
        self.answer("Damals habe ich nur zwei Stunden geschlafen.")
        records = {record["item_id"]: record for record in self.guide.records}
        self.assertIn("vier Stunden", records["M_RECENT_SLEEP"]["turns"][0]["answer"])
        self.assertIn("zwei Stunden", records["M_PREVIOUS_SLEEP"]["turns"][0]["answer"])

    def test_refusal_and_qualified_no_do_not_trigger_negative_gate(self):
        for response in ("überspringen", "Nein, ich bin mir nicht sicher."):
            with self.subTest(response=response):
                self.start()
                self.answer("Nein")
                self.answer("Nein")
                self.answer(response)
                if response.startswith("Nein"):
                    self.assertEqual(self.current(), "M_IRRITABLE")
                    self.answer("überspringen")
                self.assertEqual(self.current(), "M_IRRITABLE_CURRENT")
                gate = next(record for record in self.guide.records if record["item_id"] == "M_LIFETIME_GATE")
                self.assertFalse(gate["gate_met"])

    def reach_depression_safety_item(self):
        self.start()
        for _ in range(3):
            self.answer("Nein")
        self.answer("Ja")
        self.answer("Nein")
        self.answer("Ja")
        self.assertEqual(self.current(), "D_RECENT_DESCRIBE")
        self.answer_until("D_RECENT_SUICIDALITY")

    def test_safety_item_affirmative_pauses_and_is_persisted(self):
        self.reach_depression_safety_item()
        with patch.object(app, "handle_turn", side_effect=AssertionError("No model call allowed")):
            outcome = self.answer("Ja.")
            self.assertTrue(outcome["safety_flag"])
            self.assertTrue(outcome["paused"])
            self.assertFalse(outcome["finished"])
            self.assertEqual(self.current(), "D_RECENT_SUICIDALITY")
            self.client.get("/api/interview/start")
            self.assertEqual(self.answer("Weiter")["response"], outcome["response"])
        record = json.loads(Path(self.recorder.file_path).read_text(encoding="utf-8"))
        self.assertEqual(record["active_item"]["source_page"], 46)
        self.assertEqual(record["active_item"]["turns"][0]["answer"], "Ja.")
        with SessionLocal() as db:
            session = db.get(InterviewSession, self.recorder.session_id)
            self.assertEqual(session.status, "paused")
            self.assertEqual(db.query(SystemEvent).filter_by(session_id=session.id, kind="safety_pause").count(), 1)
            self.assertEqual(db.query(ParticipantTurn).filter_by(
                session_id=session.id, item_id="D_RECENT_SUICIDALITY",
            ).one().participant_response, "Ja.")

    def test_negative_safety_item_can_continue_to_previous_depression(self):
        self.reach_depression_safety_item()
        self.assertFalse(self.answer("Nein.")["paused"])
        self.answer_until("D_PAST")
        self.answer("Ja")
        self.assertEqual(self.current(), "D_PREVIOUS_DESCRIBE")
        self.answer_until("D_PREVIOUS_SUICIDALITY")
        self.assertFalse(self.answer("Nein")["paused"])

    def test_audio_safety_pause_and_opening_preview(self):
        self.start()
        wav = encode_wav_base64(22050, np.zeros(300, dtype=np.float32))
        with (patch.dict(app.app.config, {"VOICE_ENABLED": True}),
              patch.object(app, "get_stt") as stt, patch.object(app, "get_tts") as tts):
            stt.return_value.transcribe.return_value = "Ich denke an Suizid."
            tts.return_value.synthesize.return_value = (22050, np.zeros(300, dtype=np.float32))
            app.recorder.audio_allowed = lambda: True; self.addCleanup(app.recorder.__dict__.pop, "audio_allowed", None)
            result = self.client.post("/api/chat/audio", data={
                "audio": (io.BytesIO(base64.b64decode(wav)), "audio.wav"),
                "session_id": app.recorder.session_id,
            })
            self.assertEqual(result.status_code, 200)
            events = [json.loads(line) for line in result.get_data(as_text=True).splitlines()]
            self.assertTrue(events[0]["paused"])
            self.assertTrue(events[0]["safety_flag"])
            self.assertTrue(any(event["type"] == "sentence" for event in events))
            self.client.get("/api/interview/start/audio")
            self.assertTrue(self.guide.safety_paused)

    def test_fast_path_uses_no_model_and_free_text_uses_one_judgment_call(self):
        self.start()
        prompts = []

        def capture(prompt):
            prompts.append(prompt.to_string())
            return scripted_response(prompt)

        with patch.object(app, "llm", RunnableLambda(capture)):
            for answer in ("Ja", "Nein", "Nein"):
                self.answer(answer)
            self.assertFalse(prompts)
            self.assertEqual(self.current(), "M_ELEVATED_CURRENT")
            self.answer("Nein, im letzten Monat gar nicht.")

        self.assertEqual(len(prompts), 1)
        self.assertIn("You are the Judgment Agent", prompts[0])
        self.assertIn("Gehobene Stimmung im letzten Monat", prompts[0])
        self.assertEqual(self.current(), "M_PAST")

    def test_shadow_advice_is_exported_with_the_actual_route(self):
        class DisagreeingAdapter:
            def propose(self, context):
                return BranchProposal(context.rule_id, False)

        guide = InterviewGuide(self.guide_filename, shadow_branch_agent=DisagreeingAdapter())
        recorder = SessionRecorder(guide, directory=self.recorder.directory)
        recorder.database_enabled = True
        with patch.multiple(app, interview=guide, recorder=recorder):
            self.start()
            for _ in range(3):
                self.answer("Nein")

        self.assertEqual(guide.current_question()["id"], "D_LOW_MOOD")
        record = json.loads(Path(recorder.file_path).read_text(encoding="utf-8"))        
        gate = next(item for item in record["items"] if item["item_id"] == "M_LIFETIME_GATE")
        self.assertTrue(gate["gate_met"])
        self.assertEqual(gate["routed_to"], "D_LOW_MOOD")
        self.assertEqual(gate["branch"]["comparison"], {"status": "differed", "condition_met": False})

    def test_current_screens_keep_the_symptom_and_timeframe_separate(self):
        self.start()
        for answer in ("Ja", "Nein", "Ja"):
            self.answer(answer)
        self.assertEqual(self.current(), "M_ELEVATED_CURRENT")
        self.assertIn("gehobener Stimmung", self.guide.active_prompt_text())
        self.answer("Nein.")
        self.assertEqual(self.current(), "M_IRRITABLE_CURRENT")
        self.assertIn("gereizter", self.guide.active_prompt_text())
        self.answer("Ja.")
        self.assertEqual(self.current(), "M_RECENT_DESCRIBE")
        records = {record["item_id"]: record for record in self.guide.records}
        self.assertEqual(records["M_CURRENT"]["screen_inputs"], {
            "M_ELEVATED_CURRENT": "nein", "M_EXPANSIVE_CURRENT": "nein", "M_IRRITABLE_CURRENT": "ja",
        })
        self.assertEqual(records["M_EXPANSIVE_CURRENT"]["screen_answer_from"], "M_EXPANSIVE")
        self.assertEqual(records["M_EXPANSIVE_CURRENT"]["status"], "not_asked")
        self.assertEqual(records["M_IRRITABLE_CURRENT"]["source_fields"]["intro"], "project")

    def test_clear_answer_after_clarification_can_resolve_screen(self):
        self.start()
        for answer in ("Ja", "Nein", "Nein"):
            self.answer(answer)
        self.answer("Ich weiß es nicht.")
        self.assertEqual(self.current(), "M_ELEVATED_CURRENT")
        self.answer("Nein, im letzten Monat gar nicht.")
        self.assertEqual(self.current(), "M_PAST")
        screen = next(record for record in self.guide.records if record["item_id"] == "M_ELEVATED_CURRENT")
        self.assertEqual(screen["screen_answer"], "nein")
        self.assertEqual(len(screen["turns"]), 2)

    def test_screen_classification_requires_a_quote_from_the_active_answer(self):
        self.start()
        for answer in ("Ja", "Nein", "Nein"):
            self.answer(answer)
        result = json.dumps({
            "intent": "answer", "sufficiency": "sufficient", "screen_answer": "nein",
            "evidence_quote": "A quote missing from the answer", "reasoning": "Prepared invalid evidence.",
        })
        with patch.object(app, "llm", RunnableLambda(lambda _: result)):
            self.answer("Damals war das anders, und zum letzten Monat kann ich nichts sagen.")
        self.assertEqual(self.current(), "M_ELEVATED_CURRENT")
        self.assertTrue(self.guide.is_awaiting_followup_answer())

    def test_runtime_uses_only_approved_distress_probes(self):
        for index in (1, 20):
            with self.subTest(index=index):
                self.start()
                self.answer_until("D_RECENT_DISTRESS")
                item = self.guide.current_question()
                result = json.dumps({
                    "intent": "answer", "sufficiency": "insufficient", "probe_index": index,
                    "missing_information": ["Häufigkeit"], "reasoning": "Prepared missing frequency.",
                })
                with patch.object(app, "llm", RunnableLambda(lambda _: result)):
                    response = self.answer("Es war belastend.")
                expected = item["probes"][0] if index == 1 else self.guide.messages["clarify_detail"]
                self.assertTrue(response["response"].endswith(expected))
                self.assertTrue(response["response"].startswith(self.guide.messages["clarify_intro"]))
                self.assertEqual(self.current(), "D_RECENT_DISTRESS")

    def test_last_month_followups_require_past_without_current(self):
        cases = (
            ("past only", "Nein.", "Ja.", "Ja.", "Ja.", True, True),
            ("current only", "Ja.", "Nein.", "Ja.", "Ja.", False, False),
            ("current and past", "Ja.", "Ja.", "Ja.", "Ja.", False, False),
            ("neither", "Nein.", "Nein.", "Ja.", "Ja.", False, False),
            ("current unclear", "Ich weiß es nicht.", "Ja.", "Ja.", "Ja.", False, False),
            ("current skipped", "überspringen", "Ja.", "Ja.", "Ja.", False, False),
            ("earlier core not met", "Nein.", "Ja.", "Nein.", "Nein.", False, False),
        )
        for label, current, past, manic_core, depressive_duration, manic_expected, depressive_expected in cases:
            with self.subTest(label=label):
                self.start()
                answers = {
                    **{item_id: current for item_id in (
                        "M_ELEVATED_CURRENT", "M_EXPANSIVE_CURRENT", "M_IRRITABLE_CURRENT",
                        "D_LOW_MOOD_CURRENT", "D_LOSS_INTEREST_CURRENT",
                    )},
                    "M_PAST": past,
                    "D_PAST": past,
                    "M_PREVIOUS_ENERGY": manic_core,
                    "M_PREVIOUS_ACTIVITY": manic_core,
                    "D_PREVIOUS_TWO_WEEKS": depressive_duration,
                }
                seen = set()
                for _ in range(2 * len(self.guide.questions)):
                    item = self.guide.current_question()
                    if item is None:
                        break
                    item_id = item["id"]
                    seen.add(item_id)
                    default = "Nein." if item["safety_relevant"] else "Ja."
                    self.assertFalse(self.answer(answers.get(item_id, default))["paused"])
                self.assertTrue(self.guide.is_finished())

                for prefix, expected in (("M", manic_expected), ("D", depressive_expected)):
                    for suffix in ("DISTRESS", "FUNCTION"):
                        self.assertEqual(f"{prefix}_LAST_MONTH_{suffix}" in seen, expected)
                if current == "Ja.":
                    self.assertIn("M_RECENT_FUNCTION", seen)
                    self.assertIn("D_RECENT_DISTRESS", seen)
                    self.assertIn("D_RECENT_FUNCTION", seen)

    def test_depressive_cause_questions_use_the_source_term_in_both_timeframes(self):
        questions = {q["id"]: q for q in self.guide.questions}
        for item_id in ("D_RECENT_CAUSES", "D_PREVIOUS_CAUSES"):
            with self.subTest(item_id=item_id):
                self.assertEqual(questions[item_id]["source_page"], 47)
                self.assertTrue(questions[item_id]["text"].startswith("Haben Sie kurz vor Beginn der Symptome"))

    def test_source_distress_probes_reach_question_agent_for_active_item(self):
        from agents.question_agent import generate_clarification_question

        item = next(q for q in self.guide.questions if q["id"] == "D_RECENT_DISTRESS")
        captured = []

        def question_model(prompt):
            captured.append(prompt.to_string())
            return "Wie häufig hat Sie das während dieser Phase belastet?"

        generated = generate_clarification_question(
            RunnableLambda(question_model), item,
            [{"prompt": item["text"], "answer": "Es belastet mich manchmal."}],
            ["Häufigkeit der Belastung"], mode="clarify", language="German",
        )
        self.assertIsNotNone(generated)
        self.assertEqual(len(captured), 1)
        self.assertIn("Wie oft fühlen Sie sich belastet?", captured[0])
        self.assertIn("wie lange hält diese Belastung an?", captured[0])
        self.assertIn("Wie stark ist die Belastung", captured[0])
        self.assertNotIn("Mussten Sie jemals", captured[0])
        self.assertIn("Phase im letzten Monat", captured[0])

    def test_source_symptom_instruction_is_presented_at_the_symptom_block(self):
        self.start()
        self.answer_until("M_RECENT_GRANDIOSITY")
        question = self.guide.current_question()
        self.assertIn("während dieser Episode(n)", self.guide.presentation_text(question))
        self.answer_until("D_RECENT_APPETITE")
        question = self.guide.current_question()
        self.assertIn("schlimmsten 2-wöchigen Zeitraums", self.guide.presentation_text(question))
        self.assertIn(question["text"], self.guide.presentation_text(question))

    def test_diamond_rejects_praise_for_a_reported_episode(self):
        self.start()
        with patch.object(app, "_acknowledge", return_value="Das ist gut zu hören."):
            response = self.answer("Ja.")
        self.assertTrue(response["response"].startswith(self.guide.messages["acknowledge"]))
        self.assertEqual(self.current(), "M_EXPANSIVE")

    def test_diamond_followups_use_guide_text_for_off_topic_and_explanation(self):
        from agents.judgment_agent import JudgmentResult
        import agents.interview_orchestrator as orchestrator

        for intent, mode in (("off_topic", "redirect"), ("clarification_request", "rephrase")):
            with self.subTest(intent=intent):
                self.start()
                item = self.guide.current_question()
                judgment = JudgmentResult(intent=intent, sufficiency="insufficient", reasoning="Test")
                with patch.object(orchestrator, "judge_answer", return_value=judgment), patch.object(
                    orchestrator, "generate_clarification_question",
                    side_effect=AssertionError("DIAMOND follow-up must come from the guide"),
                ):
                    response = self.answer("Heute habe ich Pizza gegessen." if intent == "off_topic"
                                           else "Ich verstehe die Frage nicht.")
                expected = item["clarification_text"] if mode == "rephrase" else self.guide.presentation_text(item)
                self.assertTrue(response["response"].endswith(expected))
                self.assertEqual(self.current(), "M_ELEVATED")
                self.assertNotIn("Pizza", expected)
                self.assertIn("vier Tage" if mode == "rephrase" else "4 Tagen", response["response"])

    def test_repeated_off_topic_answers_get_empathy_then_move_on_as_unresolved(self):
        from agents.judgment_agent import JudgmentResult
        import agents.interview_orchestrator as orchestrator

        self.start()
        original_question = self.guide.current_question()["text"]
        judgment = JudgmentResult(intent="off_topic", sufficiency="insufficient", reasoning="Test")
        with patch.object(orchestrator, "judge_answer", return_value=judgment):
            with patch.object(orchestrator, "generate_redirect_acknowledgement",
                              return_value="Reife Bananen schmecken meist süßer."):
                first = self.answer("Wie findest du Bananen in Osteuropa?")
            self.assertEqual(self.current(), "M_ELEVATED")
            self.assertTrue(first["response"].startswith("Reife Bananen schmecken meist süßer."))
            self.assertTrue(first["response"].endswith(original_question))
            self.assertIn(self.guide.messages["redirect_first"], first["response"])

            with patch.object(orchestrator, "generate_redirect_acknowledgement",
                              return_value="Ich verstehe, dass Ihnen Ihr Hund wichtig ist."):
                second = self.answer("Ich will lieber über meinen Hund sprechen.")
            self.assertEqual(self.current(), "M_EXPANSIVE")
            self.assertIn("Ihr Hund wichtig", second["response"])
            self.assertIn(self.guide.messages["skip_off_topic"], second["response"])
            self.assertTrue(second["response"].endswith(self.guide.current_question()["text"]))
            self.assertNotIn(original_question, second["response"])
            skipped = self.guide.records[0]
            self.assertEqual(skipped["item_id"], "M_ELEVATED")
            self.assertEqual(skipped["status"], "skipped")
            self.assertEqual(skipped["skip_reason"], "unresolved")
            self.assertNotIn("provisional_rating", skipped)

    def test_clear_refusal_skips_immediately_without_calling_the_model(self):
        self.start()
        original_question = self.guide.current_question()["text"]
        with patch.object(app, "llm", None):
            response = self.answer("Ich möchte diese Frage nicht beantworten.")["response"]
            self.assertEqual(self.current(), "M_EXPANSIVE")
            self.assertIn(self.guide.messages["skip_refused"], response)
            self.assertNotIn(original_question, response)
            self.assertEqual(self.guide.records[0]["skip_reason"], "refused")
            self.answer("Darauf möchte ich nicht antworten. Könnten wir weitergehen?")
        self.assertEqual(self.current(), "M_IRRITABLE")
        self.assertEqual(self.guide.records[1]["skip_reason"], "refused")

    def test_routine_feedback_varies_before_the_three_no_branch(self):
        self.start()
        replies = [self.answer("Nein.")["response"] for _ in range(3)]
        expected = ["Verstanden.", "Danke, das hilft mir für den weiteren Verlauf.", "Ich verstehe."]
        self.assertTrue(all(reply.startswith(prefix) for reply, prefix in zip(replies, expected)))
        self.assertEqual(self.current(), "D_LOW_MOOD")

    def test_explicit_free_text_negatives_resolve_the_initial_gate(self):
        self.start()
        with patch.object(app, "llm", None):
            self.answer(
                "Nein, so eine Phase hatte ich bisher noch nie. "
                "Meine Stimmung war eigentlich eher selten ungewöhnlich gut oder übermäßig gehoben."
            )
            self.answer("Überhaupt nicht. So eine Phase hatte ich noch nie.")
            self.answer("Gar nicht.")
        self.assertEqual(self.current(), "D_LOW_MOOD")
        self.assertEqual([r["screen_answer"] for r in self.guide.records[:3]], ["nein"] * 3)

    def test_reply_already_answered_rechecks_the_original_turn(self):
        self.start()
        question = self.guide.presentation_text()
        original_answer = "So etwas ist in meinem Leben noch nicht vorgekommen."
        judgments = iter([
            {"intent": "answer", "sufficiency": "ambiguous", "reasoning": "Prepared ambiguity."},
            {"intent": "answer", "sufficiency": "sufficient", "screen_answer": "nein",
             "evidence_quote": original_answer, "reasoning": "Prepared negative answer."},
        ])
        with patch.object(app, "llm", RunnableLambda(lambda _: json.dumps(next(judgments)))):
            reply = self.answer(original_answer)["response"]
            self.assertNotIn(question, reply)
            self.assertIn(self.guide.messages["clarify_binary"], reply)
            self.answer("Ich habe schon deine Frage beantwortet.")
        self.assertEqual(self.current(), "M_EXPANSIVE")
        record = self.guide.records[0]
        self.assertEqual((record["status"], record["screen_answer"]), ("answered", "nein"))
        self.assertEqual(record["judgment"]["source_turn_number"], 1)

    def test_same_episode_keeps_explicit_dates_and_separates_previous_episode(self):
        self.start()
        self.answer_until("M_RECENT_DESCRIBE")
        # Relative dates: the question is about the last month, so fixed ones would grow old.
        from datetime import date, timedelta
        from agents.printed_routes import _MONTHS
        first, last = (f"{day.day}. {_MONTHS[day.month - 1].capitalize()}"
                       for day in (date.today() - timedelta(days=17), date.today() - timedelta(days=2)))
        current = f"Ich war ungewöhnlich aktiv. Die Phase dauerte vom {first} bis zum {last}."
        model = RunnableLambda(lambda _: json.dumps({
            "intent": "answer", "sufficiency": "sufficient", "evidence_quote": current,
            "acknowledgement": "Das hilft, diese Phase zeitlich einzuordnen.",
            "reasoning": "Prepared description.",
        }))
        with patch.object(app, "llm", model):
            reply = self.answer(current)["response"]
        self.assertEqual(self.current(), "M_RECENT_PERSIST")
        self.assertTrue(reply.startswith("Das hilft, diese Phase zeitlich einzuordnen."))
        self.assertIn("Zur Phase im letzten Monat.", reply)
        reused = self.guide.records[-1]
        self.assertEqual(reused["item_id"], "M_RECENT_DATES")
        self.assertEqual(reused["not_asked_reason"], "date_range_already_answered")
        self.assertEqual(reused["reused_evidence"]["item_id"], "M_RECENT_DESCRIBE")
        self.assertIn(first, self.guide.episode_context(self.guide.current_question()))
        self.answer_until("M_PREVIOUS_DESCRIBE")
        previous = self.guide.episode_context(self.guide.current_question())
        self.assertNotIn(first, previous)
        reply = self.answer("Ich war aufgedreht und begann viele Projekte.")["response"]
        self.assertEqual(self.current(), "M_PREVIOUS_DATES")
        self.assertIn("Zur stärksten früheren Phase", reply)

    def test_rejects_placeholders_and_unreliable_restatements_in_feedback(self):
        for candidate in (
            "Das ist eine wichtige Information, Herr/Frau [Nachname].",
            "Verstehe, Sie hatten auch tagsüber Schlafprobleme.",
        ):
            with self.subTest(candidate=candidate):
                self.start()
                self.answer_until("M_RECENT_DESCRIBE")
                words = "In jener Woche war ich ungewöhnlich aufgedreht."
                model = RunnableLambda(lambda _: json.dumps({
                    "intent": "answer", "sufficiency": "sufficient", "evidence_quote": words,
                    "acknowledgement": candidate, "reasoning": "Prepared description.",
                }))
                with patch.object(app, "llm", model):
                    reply = self.answer(words)["response"]
                self.assertTrue(reply.startswith(tuple(self.guide._acknowledgements)))
                self.assertNotIn(candidate, reply)
                self.assertEqual(self.current(), "M_RECENT_DATES")

    def test_explicit_intensity_advances_at_both_late_distress_questions(self):
        self.start()
        targets = {
            "M_LAST_MONTH_DISTRESS": "M_LAST_MONTH_FUNCTION",
            "D_LAST_MONTH_DISTRESS": "D_LAST_MONTH_FUNCTION",
        }
        checked = []
        while item := self.guide.current_question():
            item_id = item["id"]
            if item_id in targets:
                with patch.object(app, "llm", None):
                    self.answer("Die Folgen haben mich im letzten Monat noch ein wenig belastet.")
                self.assertEqual(self.current(), targets[item_id])
                self.assertEqual(self.guide.records[-1]["status"], "answered")
                checked.append(item_id)
            else:
                self.answer("Nein." if item.get("safety_relevant") or item_id.endswith("_CURRENT") else (
                    "Ja." if item["binary_screen"] else "Testantwort."
                ))
        self.assertEqual(checked, list(targets))

    def test_negative_core_answers_skip_only_the_episode_detail_blocks(self):
        self.start()
        negative = {
            "M_RECENT_ENERGY", "M_RECENT_ACTIVITY", "M_PREVIOUS_ENERGY", "M_PREVIOUS_ACTIVITY",
            "D_RECENT_TWO_WEEKS", "D_PREVIOUS_TWO_WEEKS",
        }
        seen = set()
        while item := self.guide.current_question():
            seen.add(item["id"])
            self.answer("Nein." if item["id"] in negative or item["safety_relevant"] else "Ja.")
        self.assertTrue({"M_PAST", "D_LOW_MOOD", "D_PAST", "D_EPISODE_COUNT"} <= seen)
        self.assertFalse({
            "M_RECENT_HOSPITAL", "M_PREVIOUS_HOSPITAL", "D_RECENT_SLEEP", "D_PREVIOUS_SLEEP",
        } & seen)

    def test_stop_and_new_session_reset_only_via_post(self):
        self.start()
        session_id = self.recorder.session_id
        self.answer("Nein")
        self.client.get("/api/interview/start")
        self.assertEqual(self.current(), "M_EXPANSIVE")
        self.assertTrue(self.answer("Ich möchte das Interview beenden.")["finished"])
        self.start()
        self.assertNotEqual(self.recorder.session_id, session_id)
        self.assertEqual(self.current(), "M_ELEVATED")

if __name__ == "__main__":
    unittest.main()
