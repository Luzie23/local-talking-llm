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
    register = json.loads(
        (ROOT / "study_content/diamond_source_register.json").read_text(encoding="utf-8")
    )
    assert len(register["items"]) == 93  # 91 plus both severity questions of page 52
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


def test_repeated_clarifications_use_guide_then_question_agent():
    from unittest.mock import patch
    from langchain_core.runnables import RunnableLambda
    from tests.test_diamond_mood import app

    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()

        item = case.guide.current_question()
        original = item["text"]
        guide_explanation = item["clarification_text"]
        guide_alternative = item["clarification_alternatives"][0]
        agent_rephrase = (
            "Gemeint ist eine ungewöhnlich stark gehobene Stimmung. "
            "Gab es mindestens vier Tage, an denen Ihnen diese Stimmung "
            "Probleme bereitete oder andere Ihr Verhalten ungewöhnlich fanden?"
        )

        # The guide's stored wordings are used first. Only the next request
        # should call the Question Agent for a new, validated rephrasing.
        with patch.object(app, "llm", RunnableLambda(lambda _: agent_rephrase)):
            first = case.answer("ich weiß nicht, was gemeint ist")
            second = case.answer("ich verstehe die frage nich")
            third = case.answer("ich verstehe die frage immer noch nicht")

        assert case.current() == "M_ELEVATED"
        assert not case.guide.records
        assert guide_explanation in first["response"]
        assert guide_alternative in second["response"]
        assert agent_rephrase in third["response"]
        assert len({
            first["response"],
            second["response"],
            third["response"],
        }) == 3
        assert all(
            original not in response
            for response in (
                first["response"],
                second["response"],
                third["response"],
            )
        )

        # V17: after a model rephrasing the printed question is asked once more.
        assert original in case.answer("Nein, überhaupt nicht.")["response"]
        answer = case.answer("Nein, überhaupt nicht.")
        assert "neue Projekte" in answer["response"]
        assert case.current() == "M_EXPANSIVE"
        assert case.guide.records[0]["screen_answer"] == "nein"
    finally:
        case.doCleanups()

def test_cannot_answer_uses_guide_offer_then_skips_after_repeat():
    from unittest.mock import patch
    from agents.judgment_agent import JudgmentResult

    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        first_screen = case.answer("Ja.")
        assert case.current() == "M_ELEVATED_CURRENT"
        case.guide.current_question()["max_clarifications"] = 1

        cannot_answer = JudgmentResult(
            intent="cannot_answer",
            sufficiency="insufficient",
            reasoning="Participant cannot answer for the requested timeframe.",
        )

        with patch(
            "agents.interview_orchestrator.judge_answer",
            return_value=cannot_answer,
        ):
            first = case.answer(
                "Damals war das anders, und zum letzten Monat kann ich nichts sagen."
            )

            assert case.current() == "M_ELEVATED_CURRENT"
            assert case.guide.messages["gentle_intro"] in first["response"]
            assert case.guide.messages["clarify_offer"] in first["response"]
            assert case.guide.current_interaction_count("gentle") == 1
            assert "Freude an Dingen" not in first["response"]

            second = case.answer(
                "Damals war das anders, und zum letzten Monat kann ich nichts sagen."
            )

        assert case.current() == "M_EXPANSIVE"
        assert case.guide.records[-1]["status"] == "skipped"
        assert case.guide.records[-1]["skip_reason"] == "cannot_answer"
        assert case.guide.messages["skip_cannot_answer"] in second["response"]
    finally:
        case.doCleanups()

def test_uncertainty_gets_one_gentle_followup_then_explicit_refusal_skips():
    from unittest.mock import patch
    from agents.judgment_agent import JudgmentResult

    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()

        assessment = JudgmentResult(
            intent="refusal",
            sufficiency="insufficient",
        )

        with patch(
            "agents.interview_orchestrator.judge_answer",
            return_value=assessment,
        ):
            first = case.answer("Weiß ich nicht.")

        assert case.current() == "M_ELEVATED"
        assert not case.guide.records
        assert case.guide.current_interaction_count("gentle") == 1
        assert case.guide.messages["gentle_intro"] in first["response"]
        assert case.guide.messages["clarify_offer"] in first["response"]

        second = case.answer("Nein, ich möchte das nicht beantworten.")

        assert case.current() == "M_EXPANSIVE"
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

def test_d_low_mood_few_days_does_not_meet_two_week_screen():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()

        for item_id in ("M_ELEVATED", "M_EXPANSIVE", "M_IRRITABLE"):
            assert case.current() == item_id
            case.answer("Nein.")

        assert case.current() == "D_LOW_MOOD"

        case.answer(
            "Ja, letzte Woche war ich ein paar Tage ziemlich down "
            "und hatte auf nichts Lust."
        )

        record = next(
            row for row in case.guide.records
            if row["item_id"] == "D_LOW_MOOD"
        )
        assert record["status"] == "answered"
        assert record["screen_answer"] == "nein"
        assert case.current() == "D_LOSS_INTEREST"
        assert any(
            row["item_id"] == "D_LOW_MOOD_CURRENT"
            and row["status"] == "not_asked"
            for row in case.guide.records
        )
    finally:
        case.doCleanups()

def test_d_low_mood_conflicting_duration_stays_unresolved():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()

        for item_id in ("M_ELEVATED", "M_EXPANSIVE", "M_IRRITABLE"):
            assert case.current() == item_id
            case.answer("Nein.")

        assert case.current() == "D_LOW_MOOD"

        response = case.answer(
            "Ich krieg's nicht mehr zusammen: Es waren vielleicht nur ein paar "
            "Tage, vielleicht aber auch drei Wochen."
        )

        assert case.current() == "D_LOW_MOOD"
        assert all(
            row["item_id"] != "D_LOW_MOOD"
            for row in case.guide.records
        )
        assert response["response"]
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

def test_session_cannot_start_without_research_consent():
    from tests.test_diamond_mood import app

    client = app.app.test_client()
    response = client.post("/api/interview/session", json={
        "research_consent": False,
        "audio_consent": False,
        "historical_retrieval_consent": False,
        "consent_version": "v1",
    })

    assert response.status_code == 403
    assert response.get_json()["error"] == "Research consent is required."

def test_skipped_record_cannot_release_follow_up_even_with_a_stale_screen_value():
    guide = InterviewGuide(str(GUIDE))
    guide.records.append({
        "item_id": "M_ELEVATED", "status": "skipped", "skip_reason": "refused", "screen_answer": "ja",
    })
    assert guide._move_to("M_ELEVATED_CURRENT")["id"] == "M_EXPANSIVE"
    assert guide.records[-1]["observed_answer"] is None
@pytest.mark.parametrize("answer", [
    "So Anfang Dezember bis jetzt ungefähr.",
    "Anfang Dezember hat’s angefangen, und es läuft noch.",
])
def test_ongoing_episode_dates_advance_in_chat(answer):
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to("D_RECENT_DATES")

        reply = case.answer(answer)

        assert case.current() == "D_RECENT_CHANGE"
        assert case.guide.records[-1]["status"] == "answered"
        assert reply["response"].endswith(
            case.guide.current_question()["text"]
        )
    finally:
        case.doCleanups()


@pytest.mark.parametrize("generated,expected", [
    (
        "Wie haben Sie den Zeitraum von Anfang Dezember bis heute konkret erlebt?",
        "Auf welchen ungefähren Zeitraum würden Sie diese Phase eingrenzen?",
    ),
    (
        "Wann hat die Phase ungefähr aufgehört?",
        "Wann hat die Phase ungefähr aufgehört?",
    ),
])
def test_date_clarification_stays_focused(generated, expected):
    from unittest.mock import patch

    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    try:
        case.setUp()
        case.start()
        case.guide._move_to("D_RECENT_DATES")

        with patch(
            "agents.interview_orchestrator.generate_clarification_question",
            return_value=generated,
        ):
            reply = case.answer("Anfang Dezember.")

        assert case.current() == "D_RECENT_DATES"
        assert reply["response"].endswith(expected)

        case.answer("Es läuft noch.")

        assert case.current() == "D_RECENT_CHANGE"
    finally:
        case.doCleanups()

@pytest.mark.parametrize("quote,valid", [
    ('"Selbst duschen war mir zu viel."", ', True),
    ("<<<Selbst duschen war mir zu viel.>>>", True),
    ('"Duschen war kein Problem."", ', False),
    ("<<<Duschen war kein Problem.>>>", False),
    ("", False),
])
def test_open_answer_acknowledgement(quote, valid):
    from unittest.mock import Mock, patch
    from langchain_core.runnables import RunnableLambda
    from agents.judgment_agent import OllamaLLM

    guide = InterviewGuide(str(GUIDE))
    guide._move_to("D_RECENT_DESCRIBE")

    answer = "Selbst duschen war mir zu viel."
    ack = "Das klingt sehr belastend."

    raw = json.dumps({
        "intent": "answer",
        "sufficiency": "sufficient",
        "evidence_quote": quote,
        "acknowledgement": ack,
        "reasoning": "Prepared test answer.",
    })

    fake = RunnableLambda(lambda _: raw)

    with patch.multiple(
        harness.app,
        interview=guide,
        recorder=Mock(database_enabled=False, session_id=None),
        llm=OllamaLLM(model="test"),
    ), patch.object(
        OllamaLLM, "bind", return_value=fake
    ) as bind:
        reply = harness.app.app.test_client().post(
            "/api/chat", json={"text": answer}
        )

    required = bind.call_args.kwargs["format"]["required"]

    assert {"evidence_quote", "acknowledgement", "reasoning"} <= set(required)
    assert reply.status_code == 200
    assert guide.current_question()["id"] == "D_RECENT_DATES"
    assert guide.records[-1]["judgment"]["evidence_quote"] == (
        answer if valid else ""
    )
    assert (ack in reply.get_json()["response"]) == valid

# EMSAG: Prevent participant echoes and preserve the current timeframe.
@pytest.mark.parametrize("current, second, fallback, final", [
    (False, "Hielt diese Stimmung mindestens zwei Wochen an?", False, "nein"),
    (True, "Waren Sie im letzten Monat so niedergeschlagen?", False, "ja"),
    (True, "War das so?", True, "nein"),
    (True, "Mal mehr, mal weniger? War das im letzten Monat so?", True, "ja"),
    (True, "Mal mehr, mal weniger – konnten Sie das im letzten Monat bestätigen?", True, "ja"),
    (True, "Mal mehr, mal weniger. Waren Sie im letzten Monat niedergeschlagen?", True, "nein"),
    (True, "Wie stark war das im letzten Monat?", True, "ja"),
    (True, "Können Sie mir sagen, wie stark das im letzten Monat war?", True, "nein"),
])
def test_clarify_rejects_echo_and_keeps_month(monkeypatch, current, second, fallback, final):
    from unittest.mock import Mock
    from langchain_core.runnables import RunnableLambda
    from agents.judgment_agent import JudgmentResult

    guide = InterviewGuide(str(GUIDE))
    guide._move_to("D_LOW_MOOD")
    app = harness.app
    monkeypatch.setattr(app, "interview", guide)
    monkeypatch.setattr(app, "recorder", Mock(database_enabled=False, session_id=None))
    client = app.app.test_client()

    def say(text):
        r = client.post("/api/chat", json={"text": text})
        assert r.status_code == 200
        return r.get_json()["response"]

    if current:
        say("Ja.")

    item = "D_LOW_MOOD_CURRENT" if current else "D_LOW_MOOD"
    assert guide.current_question()["id"] == item

    model = Mock(side_effect=["Mal mehr, mal weniger?", second])
    judgment = JudgmentResult(
        intent="answer",
        sufficiency="ambiguous",
        reasoning="Test",
    )

    monkeypatch.setattr(app, "llm", RunnableLambda(lambda prompt: model(prompt)))
    monkeypatch.setattr(
        "agents.interview_orchestrator.judge_answer",
        Mock(return_value=judgment),
    )

    # V17: screening items use the prepared follow-up first; this test covers the reserve path.
    monkeypatch.setattr("agents.interview_orchestrator._fixed_screen_followup", lambda *_: None)
    reply = say("Ja, eigentlich immer noch. Mal mehr, mal weniger.")

    assert model.call_count == 2
    assert guide.current_question()["id"] == item
    assert reply.endswith(guide.active_prompt_text())
    assert "Mal mehr" not in reply
    assert reply.count("?") == 1

    if current:
        assert "im letzten Monat" in reply

    if fallback:
        assert reply.endswith("Traf das im letzten Monat auf Sie zu?")
    else:
        assert reply == second

    if not fallback:
        # V17: a bare yes or no to a question written by the model does not decide the item.
        model.side_effect = None
        model.return_value = ""
        say(final)
        assert not any(r["item_id"] == item and r.get("screen_answer") for r in guide.records)
        return
    say(final)

    record = next(r for r in guide.records if r["item_id"] == item)
    assert record["screen_answer"] == final


@pytest.fixture
def scripted_chat(monkeypatch):
    """Run the real chat route and both agents with scripted model outputs."""
    from unittest.mock import Mock
    from langchain_core.runnables import RunnableLambda

    guide = InterviewGuide(str(GUIDE))
    model = Mock()
    monkeypatch.setattr(harness.app, "interview", guide)
    monkeypatch.setattr(harness.app, "recorder", Mock(database_enabled=False, session_id=None))
    monkeypatch.setattr(harness.app, "llm", RunnableLambda(lambda prompt: model(prompt.to_string())))
    client = harness.app.app.test_client()

    def say(text):
        response = client.post("/api/chat", json={"text": text})
        assert response.status_code == 200
        return response.get_json()["response"]

    return guide, model, say


@pytest.mark.parametrize("stale_quote", [False, True], ids=["latest", "earlier"])
def test_current_screen_uses_latest_reply_after_clarification(scripted_chat, monkeypatch, stale_quote):
    guide, model, say = scripted_chat
    monkeypatch.setattr("agents.interview_orchestrator._fixed_screen_followup", lambda *_: None)  # reserve path
    guide._move_to("D_LOW_MOOD")
    say("Ja.")
    assert guide.current_question()["id"] == "D_LOW_MOOD_CURRENT"

    earlier = "Ja, eigentlich immer noch. Mal mehr, mal weniger."
    latest = "Ja, letzten Monat ging’s mir auch so. An manchen Tagen halt schlimmer als an anderen."
    followup = "Traf das im letzten Monat auf Sie zu?"
    retry = "Ist diese Stimmung im letzten Monat aufgetreten?"
    model.side_effect = [
        json.dumps(dict(intent="answer", sufficiency="ambiguous", evidence_quote=earlier)),
        followup,
        json.dumps(dict(intent="answer", sufficiency="sufficient", screen_answer="ja",
                        evidence_quote=earlier if stale_quote else latest)),
        "Mal mehr, mal weniger – konnten Sie das im letzten Monat bestätigen?",
        retry,
    ]

    assert say(earlier) == followup
    reply = say(latest)
    prompt = model.call_args_list[2].args[0]
    assert prompt.index(earlier) < prompt.index(followup)
    assert prompt.index(followup) < prompt.index("THIS IS THE LATEST ANSWER") < prompt.index(latest)

    records = [r for r in guide.records if r["item_id"] == "D_LOW_MOOD_CURRENT"]
    if stale_quote:
        # Stay on this item without echoing the first turn in the next question.
        assert not records
        assert guide.current_question()["id"] == "D_LOW_MOOD_CURRENT"
        # The approved explanation comes before a wording by the model.
        assert reply.endswith(guide.current_question()["clarification_text"]) and "Mal mehr" not in reply
    else:
        assert records[0]["screen_answer"] == "ja"
        assert records[0]["judgment"]["evidence_quote"] == latest
        assert guide.current_question()["id"] == "D_LOSS_INTEREST"
        assert reply.endswith(guide.current_question()["text"])


def test_chat_rotates_das_klingt_but_keeps_empathy(scripted_chat):
    guide, model, say = scripted_chat
    empathy = "Das klingt wirklich belastend."
    turns = [
        ("Nee, so extrem gut drauf war ich eigentlich noch nie.", "nein",
         "Das klingt, als hätten Sie eine sehr normale Stimmung erlebt."),
        ("Nö, sowas kenn ich auch nicht von mir.", "nein", "Das klingt, als hätten Sie das nie erlebt."),
        ("So eine gereizte Phase hatte ich nie.", "nein", "Das klingt nach einer klaren Aussage."),
        ("Ja, seit drei Wochen bin ich traurig und fühle mich allein.", "ja", empathy),
        ("Ja, im letzten Monat war das auch so.", "ja", "Das klingt gerade echt schwer."),
    ]
    model.side_effect = [
        json.dumps(dict(intent="answer", sufficiency="sufficient", screen_answer=screen,
                        evidence_quote=answer, acknowledgement=ack))
        for answer, screen, ack in turns
    ]
    replies = [say(answer) for answer, _, _ in turns]
    assert model.call_count == len(turns)
    assert [i for i, reply in enumerate(replies) if "das klingt" in reply.casefold()] == [3]
    assert replies[3].startswith(empathy)
    assert guide.current_question()["id"] == "D_LOSS_INTEREST"
    guide.reset()
    assert guide.next_acknowledgement(empathy) == empathy


def test_chat_uses_guide_feedback_for_a_factual_reply(scripted_chat):
    guide, model, say = scripted_chat
    answer = "Nee, so extrem gut drauf war ich eigentlich noch nie."
    model.return_value = json.dumps(dict(
        intent="answer", sufficiency="sufficient", screen_answer="nein",
        evidence_quote=answer, acknowledgement="",
    ))

    reply = say(answer)
    instructions = " ".join(model.call_args.args[0].split())
    assert 'return "" for acknowledgement' in instructions
    assert 'even if the answer starts with "Nein"' in instructions
    assert guide.current_question()["id"] == "M_EXPANSIVE"
    assert reply == guide.messages["acknowledge"] + " " + guide.presentation_text()


@pytest.mark.parametrize("suggestion", [
    pytest.param("Das klingt nach einer ruhigen Zeit für Sie.", id="calm-period"),
    pytest.param("Das klingt nach einer ziemlich normalen Stimmung.", id="normal-mood"),
    pytest.param("Das klingt nach einer entspannten Phase.", id="relaxed-phase"),
    pytest.param("Das klingt nach einem stabilen Verlauf.", id="stable-course"),
    pytest.param("Das klingt nach einem unauffälligen Alltag.", id="unremarkable-routine"),
])
def test_chat_filters_unfounded_interpretation_before_empathy(scripted_chat, suggestion):
    guide, model, say = scripted_chat
    neutral = "Nee, so extrem gut drauf war ich eigentlich noch nie."
    distress = "Nein, so eine Phase hatte ich nie. Ich fühle mich aber sehr allein."
    empathy = "Das klingt wirklich belastend."
    model.side_effect = [
        json.dumps(dict(intent="answer", sufficiency="sufficient", screen_answer="nein",
                        evidence_quote=text, acknowledgement=feedback))
        for text, feedback in [(neutral, suggestion), (distress, empathy)]
    ]

    # Start with a fresh guide so the cooldown cannot mask an invalid interpretation.
    first = say(neutral)
    assert guide.current_question()["id"] == "M_EXPANSIVE"
    assert first == guide.messages["acknowledge"] + " " + guide.presentation_text()

    # A rejected suggestion must not suppress the next appropriate acknowledgement.
    second = say(distress)
    assert model.call_count == 2
    assert guide.current_question()["id"] == "M_IRRITABLE"
    assert second == empathy + " " + guide.presentation_text()


@pytest.mark.parametrize("answer, screen, empathy", [
    pytest.param("Ja, seit drei Wochen bin ich traurig und fühle mich allein.",
                 "ja", "Das klingt wirklich belastend.", id="loneliness"),
    pytest.param("Ja, seit dem Tod meines Opas bin ich schon drei Wochen richtig traurig.",
                 "ja", "Es tut mir leid, dass Sie Ihren Opa verloren haben.", id="bereavement"),
    pytest.param("Ja, die letzten drei Wochen waren echt schwer für mich.",
                 "ja", "Das klingt nach einer schweren Zeit für Sie.", id="difficult-period"),
    pytest.param("Nein, so eine Phase hatte ich nie. Aber ich fühle mich gerade richtig allein.",
                 "nein", "Das klingt nach einer sehr einsamen Situation.", id="distress-after-no"),
])
def test_chat_preserves_grounded_empathy(scripted_chat, answer, screen, empathy):
    guide, model, say = scripted_chat
    guide._move_to("D_LOW_MOOD")
    model.return_value = json.dumps(dict(
        intent="answer", sufficiency="sufficient", screen_answer=screen,
        evidence_quote=answer, acknowledgement=empathy,
    ))

    reply = say(answer)
    expected_item = "D_LOW_MOOD_CURRENT" if screen == "ja" else "D_LOSS_INTEREST"
    assert guide.current_question()["id"] == expected_item
    # Flask adds the project introduction before the current-period question.
    item = guide.current_question()
    intro = item["intro"] if screen == "ja" else ""
    assert reply == " ".join(filter(None, (empathy, intro, item["text"])))
