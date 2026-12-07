import json
from pathlib import Path

import pytest
import yaml

from tests import test_diamond_mood as harness
from interview_guide import GuideConfigError, InterviewGuide
from agents.printed_routes import printed_successor

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "study_content/interviews/diamond_mood_de.yaml"


def test_source_wording_and_visible_order():
    guide = InterviewGuide(str(GUIDE))
    register = json.loads((ROOT / "study_content/diamond_source_register.json").read_text())
    assert len(register["items"]) == 91
    for item in guide.questions:
        if item["id"] in register["items"]:
            row = register["items"][item["id"]]
            assert guide.presentation_text(item) == " ".join(filter(None, (row["intro"], row["question"])))
            assert item["probes"] == row["probes"]
    assert len(register["study_controls"]) == 2


def test_source_drift_blocks_start(tmp_path):
    data = yaml.safe_load(GUIDE.read_text())
    data["sections"][0]["questions"][0]["text"] += "?"
    path = tmp_path / "edited.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(GuideConfigError):
        InterviewGuide(str(path))


def test_active_chat_pairs_lifetime_and_current_screen():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        for answer, expected in (("Ja", "M_ELEVATED_CURRENT"), ("Nein", "M_EXPANSIVE"),
                                 ("Ja", "M_EXPANSIVE_CURRENT"), ("Nein", "M_IRRITABLE")):
            reply = case.answer(answer)
            assert case.current() == expected
            assert reply["response"].endswith(case.guide.current_question()["text"])
    finally:
        case.doCleanups()


@pytest.mark.parametrize("answer,expected", [("ja", "GRANDIOSITY"), ("nein", "FOUR_DAYS"), (None, "FOUR_DAYS")])
def test_week_review(answer, expected):
    target, record = printed_successor({"id": "M_RECENT_WEEK"}, [], "M_RECENT_FOUR_DAYS", lambda *_: answer)
    assert target == "M_RECENT_" + expected
    assert record["outcome"] == (answer or "pending_clinical_review")


def test_depression_upper_bound():
    records = [dict(item_id="D_RECENT_" + field, status="answered", turns=[{"answer": "Nein."}])
               for field in ("APPETITE", "SLEEP", "MOTOR", "ENERGY", "GUILT")]
    item = {"id": "D_RECENT_SYMPTOMS_CURRENT"}
    assert printed_successor(item, records, "D_RECENT_DISTRESS")[0] == "D_PAST"
    records[-1]["status"] = "skipped"
    assert printed_successor(item, records, "D_RECENT_DISTRESS")[1]["outcome"] == "pending_clinical_review"


def test_repeated_clarifications_reformulate_and_hold_item():
    from unittest.mock import patch
    from langchain_core.runnables import RunnableLambda
    from tests.test_diamond_mood import app

    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        original = case.guide.current_question()["text"]
        generated = iter((
            f"Mit Hochstimmung ist ein ungewöhnlich starkes Hoch gemeint. {original}",
            "Gemeint ist eine Stimmung, die viel stärker gehoben ist als sonst. "
            "Haben Sie sich mindestens vier Tage so gefühlt und dadurch Probleme bekommen oder wirkten auf andere ungewohnt?",
            "Entscheidend ist eine auffällig gute Stimmung über mehrere Tage. "
            "Gab es mindestens vier Tage mit solchen Schwierigkeiten oder wirkte Ihr Verhalten dadurch auf andere fremd?",
        ))
        with patch.object(app, "llm", RunnableLambda(lambda _: next(generated))):
            first = case.answer("ich weiß nicht, was gemeint ist")
            second = case.answer("ich verstehe die frage nich")
        assert case.current() == "M_ELEVATED"
        assert not case.guide.records
        assert original not in first["response"] and original not in second["response"]
        assert first["response"] != second["response"]
        assert "stärker gehoben" in first["response"]
        assert "auffällig gute Stimmung" in second["response"]
        answer = case.answer("Nein, überhaupt nicht.")
        assert "neue Projekte" in answer["response"]
        assert case.current() == "M_EXPANSIVE"
        assert case.guide.records[0]["screen_answer"] == "nein"
    finally:
        case.doCleanups()


def test_uncertainty_remains_open_even_if_the_model_mistakes_it_for_refusal():
    from unittest.mock import patch
    from agents.judgment_agent import JudgmentResult

    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        assessment = JudgmentResult(intent="refusal", sufficiency="insufficient")
        with patch("agents.interview_orchestrator.judge_answer", return_value=assessment):
            first = case.answer("Weiß ich nicht.")
            second = case.answer("Ich kann mich gerade nicht erinnern.")
        assert case.current() == "M_ELEVATED"
        assert not case.guide.records
        assert first["response"] != second["response"]
        case.answer("Nein, ich möchte das nicht beantworten.")
        assert case.guide.records[0]["skip_reason"] == "refused"
        assert case.guide.records[0].get("screen_answer") is None
    finally:
        case.doCleanups()


@pytest.mark.parametrize("item_id, previous_prefix, target", [
    ("M_PAST", "M_PREVIOUS_", "D_LOW_MOOD"),
    ("D_PAST", "D_PREVIOUS_", None),
])
def test_refusal_exits_the_earlier_episode_block(item_id, previous_prefix, target):
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to(item_id)
        reply = case.answer("Ich möchte das nicht beantworten.")
        assert (case.current() if case.guide.current_question() else None) == target
        assert "Wir lassen die Frage aus." in reply["response"]
        assert "Können Sie diese Periode" not in reply["response"]
        assert all(not row["item_id"].startswith(previous_prefix) for row in case.guide.records)
        record = case.guide.records[0]
        assert record["skip_reason"] == "refused"
        assert record.get("screen_answer") is None
    finally:
        case.doCleanups()


def test_study_control_has_no_section_heading_in_chat():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to("M_RECENT_CAUSES")
        reply = case.answer("Ich habe meine Medikamente nicht geändert.")
        assert case.current() == "M_PAST"
        assert "Gab es früher eine eigenständige Phase" in reply["response"]
        assert "Abschnitt" not in reply["response"]
        assert "Zur stärksten" not in reply["response"]
        case.answer("Ja, auf jeden Fall.")
        assert case.current() == "M_PREVIOUS_DESCRIBE"
        assert next(row for row in case.guide.records if row["item_id"] == "M_PAST")["screen_answer"] == "ja"
    finally:
        case.doCleanups()


@pytest.mark.parametrize("mood,diagnosed,expected", [
    ("ja", True, "D_CHRONIC_COMPARISON"),
    ("ja", False, "D_LOSS_INTEREST"),
    (None, True, "D_LOSS_INTEREST"),
])
def test_chronic_comparison_requires_both_confirmations(mood, diagnosed, expected):
    guide = InterviewGuide(str(GUIDE))
    if mood:
        guide.records.append({"item_id": "D_LOW_MOOD", "status": "answered", "screen_answer": mood})
    if diagnosed:
        guide.clinical_reviewer = lambda *_: "ja"
    assert guide._move_to("D_CHRONIC_COMPARISON")["id"] == expected


def test_count_precedes_symptom_groups_once():
    guide = InterviewGuide(str(GUIDE))
    guide.records.extend(
        {"item_id": item, "status": "answered", "screen_answer": "ja"}
        for item in ["D_RECENT_TWO_WEEKS", "D_PREVIOUS_TWO_WEEKS"]
    )
    assert guide._move_to("D_RECENT_CORE_GATE")["id"] == "D_EPISODE_COUNT"
    guide.records.append({"item_id": "D_EPISODE_COUNT", "status": "answered"})
    assert guide._move_to("D_PREVIOUS_CORE_GATE")["id"] == "D_PREVIOUS_APPETITE"


def test_old_onset_alone_does_not_establish_old_end():
    from agents.printed_routes import previous_period_only
    assert previous_period_only("Es hat vor etwa acht Monaten angefangen und dann etwa sechs Tage gedauert.")
    assert not previous_period_only("Es begann vor acht Monaten und endete vor drei Tagen.")


@pytest.mark.parametrize("scenario,last,target", [
    ("p38_week", "M_RECENT_WEEK", "M_RECENT_GRANDIOSITY"),
    ("p46_fewer_than_five", "D_RECENT_SYMPTOMS_CURRENT", "D_PAST"),
])
def test_printed_paths_through_chat(scenario, last, target):
    cases = json.loads((ROOT / "tests/fixtures/printed_routes.json").read_text())
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        if scenario == "p38_week":
            case.guide.clinical_reviewer = lambda page, row, *_: "ja" if (page, row) == (38, 3) else None
        for _ in range(45):
            active = case.current()
            reply = case.answer(cases[scenario][active])
            if active == last:
                assert case.current() == target
                assert reply["response"].endswith(case.guide.current_question()["text"])
                record = next(r for r in case.guide.records if r["item_id"] == last)
                assert record["printed_decision"]["destination"] == target
                break
        else:
            pytest.fail(f"Scenario did not reach {last}")
    finally:
        case.doCleanups()


@pytest.mark.parametrize("scope", ["RECENT", "PREVIOUS"])
@pytest.mark.parametrize("vote", ["ja", "nein", None])
def test_depression_clinician_outcomes(scope, vote):
    next_id = "D_" + scope + "_DISTRESS"
    dest, decision = printed_successor({"id": "D_" + scope + "_SYMPTOMS_CURRENT"}, [], next_id, lambda *_: vote)
    expected_no = "D_PAST" if scope == "RECENT" else "D_LAST_MONTH_GATE"
    assert dest == (expected_no if vote == "nein" else next_id)
    assert decision["outcome"] == (vote or "pending_clinical_review")


def test_active_safety_pause_persists():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to("D_RECENT_SUICIDALITY")
        assert case.answer("Ja")["paused"]
        assert case.answer("Nein")["paused"]
        assert case.current() == "D_RECENT_SUICIDALITY"
    finally:
        case.doCleanups()


@pytest.mark.parametrize("item,page,row,yes,no", [
    ("M_RECENT_ACTIVITY", 36, 1, "M_RECENT_FUNCTION", "M_PAST"),
    ("M_RECENT_VOICES", 37, 2, "M_RECENT_WEEK", "M_RECENT_FOUR_DAYS"),
    ("M_PREVIOUS_WEEK", 38, 3, "M_PREVIOUS_GRANDIOSITY", "M_PREVIOUS_FOUR_DAYS"),
    ("M_PREVIOUS_FOUR_DAYS", 38, 4, "M_PREVIOUS_GRANDIOSITY", "M_LAST_MONTH_GATE"),
    ("M_RECENT_OBSERVED", 39, 5, "M_RECENT_CAUSES", "M_PAST"),
    ("M_RECENT_CAUSES", 39, 6, "default", "default"),
    ("D_RECENT_TWO_WEEKS", 45, 1, "D_EPISODE_COUNT", "D_PAST"),
    ("D_PREVIOUS_SYMPTOMS_CURRENT", 46, 2, "D_PREVIOUS_DISTRESS", "D_LAST_MONTH_GATE"),
    ("D_RECENT_FUNCTION", 47, 3, "D_RECENT_CAUSES", "D_PAST"),
    ("D_PREVIOUS_CAUSES", 47, 4, "default", "default"),
])
@pytest.mark.parametrize("answer", ["ja", "nein", None])
def test_episode_row_routes(item, page, row, yes, no, answer):
    def reviewer(actual_page, actual_row, condition, evidence):
        assert (actual_page, actual_row) == (page, row)
        return answer
    dest, decision = printed_successor({"id": item}, [], "default", reviewer)
    assert dest == {"ja": yes, "nein": no, None: "default"}[answer]
    assert decision["outcome"] == (answer or "pending_clinical_review")


@pytest.mark.parametrize("vote", ["ja", "nein", None])
def test_episode_outcome_boxes(vote):
    from agents.printed_routes import clinician_review
    evidence = [{"item_id": "M_RECENT_WEEK", "turns": [{"answer": "Test"}]}]
    boxes = clinician_review("M_EPISODE_REVIEW", evidence, lambda *_: vote)["episode_outcomes"]
    assert boxes["RECENT"]["7"] == (vote or "pending_clinical_review")
    assert boxes["RECENT"]["8"] == {"ja": "excluded", "nein": "nein", None: "pending_clinical_review"}[vote]
    assert boxes["PREVIOUS"]["7"] == "unassessed"
    evidence[0]["item_id"] = "D_RECENT_DATES"
    box = clinician_review("D_EPISODE_REVIEW", evidence, lambda *_: vote)
    assert box["episode_outcomes"]["RECENT"]["5"] == (vote or "pending_clinical_review")


@pytest.mark.parametrize("name,pass_votes", [
    ("BIPOLAR_I_REVIEW", ["ja", "nein"]),
    ("BIPOLAR_II_REVIEW", ["ja", "ja"]),
    ("MAJOR_DEPRESSION_REVIEW", ["ja", "nein", "nein"]),
])
def test_module_decisions(name, pass_votes):
    from agents.printed_routes import clinician_review
    prior = [{"item_id": n, "module_outcome": "nein"} for n in ("BIPOLAR_I_REVIEW", "BIPOLAR_II_REVIEW")]
    for index in range(len(pass_votes) + 1):
        for value in ("ja", "nein", None):
            votes = iter(pass_votes[:index] + [value] + pass_votes[index + 1:] + ["ja"])
            result = clinician_review(name, prior, lambda *_: next(votes))
            if value is None:
                expected = "pending_clinical_review"
            elif index == len(pass_votes):
                expected = value
            else:
                expected = "ja" if value == pass_votes[index] else "nein"
            assert result["module_outcome"] == expected
    if name != "BIPOLAR_I_REVIEW":
        prior[0]["module_outcome"] = "ja"
        assert clinician_review(name, prior, None)["module_outcome"] == "excluded"


def test_current_screen_keeps_conflicting_period_unresolved():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.answer("Ja.")
        assert case.current() == "M_ELEVATED_CURRENT"
        initial = case.answer("Ich glaube schon. Es war vor etwa acht Monaten.")
        assert initial["response"]
        case.answer("Ja.")
        assert case.current() == "M_ELEVATED_CURRENT"
        assert all(row["item_id"] != "M_ELEVATED_CURRENT" for row in case.guide.records)
        case.answer("Bitte überspringen.")
        assert case.current() == "M_EXPANSIVE"
        record = case.guide.records[-1]
        assert record["item_id"] == "M_ELEVATED_CURRENT"
        assert record["skip_reason"] == "refused"
        assert record.get("screen_answer") is None
    finally:
        case.doCleanups()


def test_recent_ending_does_not_count_as_earlier_only():
    from agents.printed_routes import previous_period_only
    assert not previous_period_only("Das war vor acht Monaten und ging bis letzte Woche.")


def test_duplicate_current_symptom_prompt_preserves_the_previous_decision():
    guide = InterviewGuide(str(GUIDE))
    guide.records.append({"item_id": "D_RECENT_SYMPTOMS_CURRENT", "status": "answered", "screen_answer": "ja"})
    for field in ("APPETITE", "SLEEP", "MOTOR", "GUILT", "FOCUS"):
        guide.records.append({
            "item_id": "D_PREVIOUS_" + field,
            "status": "answered", "turns": [{"answer": "Nein."}],
        })
    assert guide._move_to("D_PREVIOUS_SYMPTOMS_CURRENT") is None
    record = next(r for r in guide.records if r["item_id"] == "D_PREVIOUS_SYMPTOMS_CURRENT")
    assert record["not_asked_reason"] == "optional_followup_already_answered"
    assert record["answered_by"] == "D_RECENT_SYMPTOMS_CURRENT"
    assert "screen_answer" not in record
    assert record["printed_decision"]["outcome"] == "nein"
    assert record["printed_decision"]["negative_outcome_rows"] == [5]


def test_optional_followup_still_asks_when_current_symptoms_are_unresolved():
    guide = InterviewGuide(str(GUIDE))
    guide.records.append({"item_id": "D_RECENT_SYMPTOMS_CURRENT", "status": "skipped"})
    item = guide._move_to("D_PREVIOUS_SYMPTOMS_CURRENT")
    assert guide.episode_label(item) == "Jetzt geht es um den letzten Monat."
    assert guide.episode_context(item) == "Jetzt geht es um den letzten Monat."
    assert "letzten Monat" in guide.presentation_text(item)


@pytest.mark.parametrize("item_id", ["M_PREVIOUS_DATES", "D_PREVIOUS_DATES"])
def test_duration_without_end_does_not_close_dates_in_chat(item_id):
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to(item_id)
        reply = case.answer("Vor ungefähr einem Jahr war ich für etwa drei Wochen niedergeschlagen.")
        assert "Ein ungefährer Beginn und ein ungefähres Ende reichen aus." in reply["response"]
        assert case.current() == item_id
        case.answer("Die Phase begann am 3. Dezember 2025 und endete am 24. Dezember 2025.")
        assert case.current() != item_id
        assert case.guide.records[-1]["status"] == "answered"
    finally:
        case.doCleanups()


@pytest.mark.parametrize("item_id", ["M_PREVIOUS_CHANGE", "D_PREVIOUS_CHANGE"])
def test_date_range_does_not_answer_comparison_in_chat(item_id):
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to(item_id)
        reply = case.answer("Die frühere Phase begann am 3. Dezember 2025 und endete am 24. Dezember 2025.")
        assert "Es geht um den Vergleich mit Ihrem üblichen Befinden oder Verhalten." in reply["response"]
        assert case.current() == item_id
        case.answer("Ja. Normalerweise bin ich viel aktiver.")
        assert case.current() != item_id
        assert case.guide.records[-1]["status"] == "answered"
    finally:
        case.doCleanups()


@pytest.mark.parametrize("answer", [
    "Das begann vor einem Monat und dauert noch an.",
    "Vom 3. Dezember bis zum 24. Dezember.",
    "3. März und 21. März.",
    "Letzten Montag bis Freitag.",
    "Seit letzter Woche und es hält noch an.",
])
def test_date_evidence_accepts_approximate_ranges_and_ongoing_episodes(answer):
    from agents.answer_evidence import missing_episode_evidence
    assert missing_episode_evidence({"date_range_from": "D_RECENT_DESCRIBE"}, [answer]) is None


def test_cross_period_heading_is_used_in_actual_chat():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to("D_PREVIOUS_SUICIDALITY")
        reply = case.answer("Nein.")
        assert case.current() == "D_PREVIOUS_SYMPTOMS_CURRENT"
        assert "Jetzt geht es um den letzten Monat." in reply["response"]
        assert "Zur stärksten früheren depressiven Phase" not in reply["response"]
        assert reply["response"].endswith(case.guide.current_question()["text"])
    finally:
        case.doCleanups()


def test_chat_skips_optional_followup_without_skipping_earlier_review():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide.records.append({
            "item_id": "D_RECENT_SYMPTOMS_CURRENT", "status": "answered", "screen_answer": "ja",
        })
        for field in ("APPETITE", "SLEEP", "MOTOR", "GUILT", "FOCUS"):
            case.guide.records.append({
                "item_id": "D_PREVIOUS_" + field,
                "status": "answered", "turns": [{"prompt": "Synthetic", "answer": "Nein."}],
            })
        case.guide._move_to("D_PREVIOUS_SUICIDALITY")
        reply = case.answer("Nein.")
        assert reply["finished"]
        assert not reply["paused"]
        assert "Haben Sie sich im letzten Monat" not in reply["response"]
        outcome = next(r for r in case.guide.records if r["item_id"] == "D_EPISODE_REVIEW")
        assert outcome["episode_outcomes"]["PREVIOUS"]["5"] == "nein"
    finally:
        case.doCleanups()


@pytest.mark.parametrize("source,conditional,next_independent", [
    ("M_ELEVATED", "M_ELEVATED_CURRENT", "M_EXPANSIVE"),
    ("M_EXPANSIVE", "M_EXPANSIVE_CURRENT", "M_IRRITABLE"),
    ("M_IRRITABLE", "M_IRRITABLE_CURRENT", "D_LOW_MOOD"),
    ("D_LOW_MOOD", "D_LOW_MOOD_CURRENT", "D_LOSS_INTEREST"),
    ("D_LOSS_INTEREST", "D_LOSS_INTEREST_CURRENT", None),
])
@pytest.mark.parametrize("answer", ["Ja, auf jeden Fall.", "Nein, überhaupt nicht.", "Bitte überspringen."])
def test_period_follow_up_requires_confirmed_yes(source, conditional, next_independent, answer):
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to(source)
        reply = case.answer(answer)
        item = case.guide.current_question()
        active = item["id"] if item else None
        if answer.startswith("Ja"):
            assert active == conditional
            assert item["intro"] in reply["response"]
        else:
            assert active == next_independent
            record = next(row for row in case.guide.records if row["item_id"] == conditional)
            is_refusal = answer.startswith("Bitte")
            assert record["status"] == "not_asked"
            assert record.get("screen_answer") == (None if is_refusal else "nein")
    finally:
        case.doCleanups()


@pytest.mark.parametrize("lifetime,current,following", [
    ("M_ELEVATED", "M_ELEVATED_CURRENT", "M_PAST"),
    ("D_LOW_MOOD", "D_LOW_MOOD_CURRENT", "D_PAST"),
])
def test_skipped_current_screen_does_not_open_episode_details(lifetime, current, following):
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to(lifetime)
        case.answer("Ja.")
        assert case.current() == current
        case.answer("Ich möchte das nicht beantworten.")
        for _ in range(2):
            if case.current() == following:
                break
            case.answer("Nein.")
        assert case.current() == following
        branch = next(row for row in case.guide.records if row["item_id"] == lifetime[0] + "_CURRENT_GATE")
        assert branch["routed_to"] == following
        assert branch["branch"]["checks"][0]["observed_answer"] is None
    finally:
        case.doCleanups()


@pytest.mark.parametrize("item,next_independent", [
    ("D_RECENT_TWO_WEEKS", "D_PAST"),
    ("D_PREVIOUS_TWO_WEEKS", None),
])
def test_missing_duration_cannot_open_depressive_symptom_block(item, next_independent):
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to(item)
        case.guide.clinical_reviewer = lambda *_: "ja"
        case.answer("Ich möchte das nicht beantworten.")
        active = case.guide.current_question()
        assert (active["id"] if active else None) == next_independent
    finally:
        case.doCleanups()


def test_voice_is_off_for_text_release():
    from unittest.mock import patch
    from tests.test_diamond_mood import app

    client = app.app.test_client()
    assert client.get("/api/interview/start").get_json()["voice_enabled"] is False
    assert client.get("/api/interview/start/audio").status_code == 403
    assert client.post("/api/chat/audio").status_code == 403
    assert client.post("/api/interview/session", json={
        "research_consent": True, "audio_consent": True, "consent_version": "v1",
        "experimental_condition": "logo_speech",
    }).status_code == 403
    with patch.dict(app.app.config, {"VOICE_ENABLED": True}):
        assert client.get("/api/interview/start").get_json()["voice_enabled"] is True


def test_skipped_record_cannot_release_follow_up_even_with_a_stale_screen_value():
    guide = InterviewGuide(str(GUIDE))
    guide.records.append({
        "item_id": "M_ELEVATED", "status": "skipped", "skip_reason": "refused", "screen_answer": "ja",
    })
    assert guide._move_to("M_ELEVATED_CURRENT")["id"] == "M_EXPANSIVE"
    assert guide.records[-1]["observed_answer"] is None
