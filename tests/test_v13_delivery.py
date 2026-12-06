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


def test_clarification_limit_across_repeated_requests():
    from unittest.mock import patch
    from agents.judgment_agent import JudgmentResult
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        assessment = JudgmentResult(intent="clarification_request", sufficiency="insufficient",
                                    reasoning="Participant requests a definition.")
        with patch("agents.interview_orchestrator.judge_answer", return_value=assessment):
            first = case.answer("Was bedeutet das?")
            assert case.current() == "M_ELEVATED"
            assert first["pieces"][-1]["kind"] == "question"
            case.answer("Was bedeutet das?")
            assert case.current() != "M_ELEVATED"
            assert case.guide.records[0]["skip_reason"] == "unresolved"
    finally:
        case.doCleanups()


@pytest.mark.parametrize("eligible", [True, False])
def test_chronic_comparison_requires_clinician(eligible):
    guide = InterviewGuide(str(GUIDE))
    if eligible:
        guide.clinical_reviewer = lambda *_: "ja"
    target = guide._move_to("D_CHRONIC_COMPARISON")
    assert target["id"] == ("D_CHRONIC_COMPARISON" if eligible else "D_LOSS_INTEREST")


def test_count_precedes_symptom_groups_once():
    guide = InterviewGuide(str(GUIDE))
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
        assert initial["response"].endswith(case.guide.current_question()["text"])
        case.answer("Ja.")
        assert case.current() == "M_EXPANSIVE"
        record = case.guide.records[-1]
        assert record["item_id"] == "M_ELEVATED_CURRENT"
        assert record["status"] == "skipped"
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
