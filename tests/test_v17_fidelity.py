"""V17: printed DIAMOND-G flow, complete answers, safety pause and no repeated loops.

All answers are synthetic. Model judgments are prepared, so these tests check the
program logic and not the quality of the language model.
"""
import random
from unittest.mock import patch

import pytest

from tests import test_diamond_mood as harness
from tests.test_v13_delivery import GUIDE
from agents.answer_evidence import low_mood_duration
import agents.interview_orchestrator as orchestrator
from agents.judgment_agent import JudgmentResult, enforce_rules
from agents.printed_routes import clinician_review, episode_status
from safety_check import safety_item_status

NO = ("Nein.", "nein")
DATES = ("Vom 1. März 2026 bis 20. März 2026.", None)
SCREENS_NO = {key: NO for key in ("M_ELEVATED", "M_EXPANSIVE", "M_IRRITABLE")}


def judged(text, screen=None, intent="answer", sufficiency="sufficient"):
    return JudgmentResult(intent=intent, sufficiency=sufficiency, screen_answer=screen,
                          evidence_quote=text if intent == "answer" else "", reasoning="Prepared.")


@pytest.fixture
def chat():
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    case.setUp()
    case.start()
    yield case
    case.doCleanups()


def say(case, text, judgment=None):
    with patch("agents.interview_orchestrator.judge_answer", return_value=judgment or judged(text)) as model:
        reply = case.answer(text)
    reply["model_calls"] = model.call_count
    return reply


def walk(case, answers, start=None, limit=200):
    """Answer until the interview ends. Unlisted items get "Ja.", safety items "Nein."."""
    if start:
        case.guide._move_to(start)
    path = []
    for _ in range(limit):
        item = case.guide.current_question()
        if item is None:
            return path
        if not path or path[-1] != item["id"]:
            path.append(item["id"])
        default = DATES if item["id"].endswith("_DATES") else NO if item["safety_relevant"] else ("Ja.", "ja")
        text, screen = answers.get(item["id"], default)
        say(case, text, judged(text, screen))
        assert not case.guide.safety_paused
    pytest.fail(f"Interview did not end: {path[-5:]}")


def record(case, item_id):
    return next(row for row in case.guide.records if row["item_id"] == item_id)


# --- Safety ------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "Ja.", "Ja, manchmal schon.", "Ich denke oft an den Tod.", "Ich habe es einmal versucht.",
    "Früher schon.", "Manchmal.", "Vielleicht.", "Nein, aber ich denke oft an den Tod.",
    "Ich kann nicht aufhören, an Suizid zu denken.", "Nein, ich will nicht mehr leben.",
    "Nein, nie ernsthaft.", "Nein, momentan nicht.", "Es gab so Gedanken.",
    "Ich hatte schon einen Plan.", "Ich möchte diese Frage nicht beantworten. Ich habe es versucht.",
    "Ich verstehe die Frage nicht, aber ja, oft.", "Nein?",
])
@pytest.mark.parametrize("item", ["D_RECENT_SUICIDALITY", "D_PREVIOUS_SUICIDALITY"])
def test_safety_item_pauses_unless_clearly_denied(chat, item, text):
    chat.guide._move_to(item)
    # Even a wrong "nein" from the model must not hide these answers.
    assert say(chat, text, judged(text, "nein"))["paused"]
    assert chat.current() == item


@pytest.mark.parametrize("text", [
    "Nein.", "Nein, nie.", "Nein, gar nicht.",
    "Nein. So etwas hatte ich nie.", "Nein, daran habe ich nie gedacht.",
])
def test_clear_denial_of_safety_item_continues(chat, text):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    reply = say(chat, text)
    assert not reply["paused"]
    assert chat.current() == "D_RECENT_SYMPTOMS_CURRENT"


def test_safety_item_can_be_explained_or_skipped(chat):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    with patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
        assert not say(chat, "Was meinen Sie mit geplant?", judged("", intent="clarification_request",
                                                                  sufficiency="insufficient"))["paused"]
    assert chat.current() == "D_RECENT_SUICIDALITY"
    assert not say(chat, "Bitte überspringen.")["paused"]
    assert record(chat, "D_RECENT_SUICIDALITY")["status"] == "skipped"


@pytest.mark.parametrize("second,paused", [("Nein.", False), ("Ja, einmal.", True), ("Schwer zu sagen.", True)])
def test_partial_denial_asks_the_rest_of_the_question(chat, second, paused):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    first = say(chat, "Keine Suizidgedanken.")
    assert not first["paused"] and "versucht, sich umzubringen?" in first["response"]
    assert say(chat, second, judged(second))["paused"] is paused


@pytest.mark.parametrize("intent", ["off_topic", "unclear", "cannot_answer", "clarification_request"])
def test_unresolved_safety_item_pauses_instead_of_moving_on(chat, intent):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    with patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
        for _ in range(7):
            if say(chat, "Hm.", judged("", intent=intent, sufficiency="insufficient"))["paused"]:
                break
    assert chat.guide.safety_paused and chat.current() == "D_RECENT_SUICIDALITY"


def test_declined_safety_item_is_logged(chat):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    assert not say(chat, "Bitte überspringen.")["paused"]
    assert any(event["kind"] == "safety_item_declined" for event in chat.recorder.system_events)


def test_keyword_still_pauses_outside_the_safety_item(chat):
    assert say(chat, "Ich habe an Suizid gedacht.")["paused"]


def test_safety_status_labels():
    assert safety_item_status("Nein, überhaupt nicht.") == "denied"
    assert safety_item_status("Mir ging es da nicht gut.") == "open"
    assert safety_item_status("") == "open"


# --- Low mood duration -------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("Ja, letzte Woche war ich ein paar Tage ziemlich down.", "short"),
    ("Vor zwei Jahren ein paar Tage.", "short"),
    ("Ja, ich war monatelang niedergeschlagen, nur ein paar Tage waren besser.", None),
    ("Ja, vor zwei Jahren sechs Wochen lang, und letzte Woche wieder ein paar Tage.", None),
    ("Ich war ständig niedergeschlagen, nur ein paar Tage waren besser.", "conflict"),
    ("Ja, fast ein Jahr lang. Vor ein paar Tagen fing es wieder an.", None),
    ("Ja, sehr lange.", None),
    ("Ja, die letzten drei Wochen war ich bis auf ein paar Tage niedergeschlagen.", None),
    ("Ja, 20 Tage lang, nur ein paar Tage ging es mir okay.", None),
    ("Ja, bis auf ein paar Tage war ich niedergeschlagen.", "conflict"),
    ("In den letzten drei Wochen ein paar Tage.", "conflict"),
    ("Ja, in den letzten drei Wochen war ich nur ein paar Tage fröhlich, sonst traurig.", "conflict"),
    ("Nur ein paar Tage, vor drei Wochen.", "short"),
    ("Ich war traurig, nur ein paar Tage.", "short"),
    ("Den ganzen Januar war ich jeden Tag völlig am Boden und ein paar Tage krankgeschrieben.", "conflict"),
    ("Ich war völlig am Boden, ein paar Tage lag ich nur im Bett.", "conflict"),
    ("Früher war ich nur ein paar Tage traurig. Nach der Trennung hielt das von Januar bis März an.", "conflict"),
    ("Von Januar bis März war ich tieftraurig und ein paar Tage krankgeschrieben.", "conflict"),
])
def test_low_mood_duration(text, expected):
    assert low_mood_duration(text) == expected


def test_long_low_mood_stays_yes_and_conflict_is_asked_once(chat):
    chat.guide._move_to("D_LOW_MOOD")
    text = "Ich war ständig niedergeschlagen, nur ein paar Tage waren besser."
    assert "zwei Wochen" in say(chat, text, judged(text, "ja"))["response"]
    say(chat, "Ja.")
    assert record(chat, "D_LOW_MOOD")["screen_answer"] == "ja"
    assert chat.current() == "D_LOW_MOOD_CURRENT"


# --- Complete answers --------------------------------------------------------
def test_compound_symptom_asks_each_missing_printed_part_once(chat):
    chat.guide._move_to("D_RECENT_MOTOR")
    first = say(chat, "Ich war total unruhig.", judged("Ich war total unruhig.", "ja"))
    assert first["response"].endswith("War dies etwas, was anderen auffallen würde?")
    second = say(chat, "Ja.")
    assert second["response"].endswith("War das fast jeden Tag der Fall?")
    assert second["model_calls"] == 0
    say(chat, "Weiß ich nicht mehr.", judged("", intent="cannot_answer", sufficiency="insufficient"))
    assert chat.current() == "D_RECENT_ENERGY"
    row = record(chat, "D_RECENT_MOTOR")
    assert row["status"] == "answered" and row["item_answer"] == "ja"
    assert row["item_details"] == {"observable": "ja", "daily": "open"}


@pytest.mark.parametrize("text", ["Nein, so eine Zeit kenne ich nicht.", "So eine Phase gab es bei mir nie.",
                                  "Nein, das kenne ich nicht."])
def test_plain_german_denials_need_no_model(chat, text):
    assert say(chat, text)["model_calls"] == 0
    assert record(chat, "M_ELEVATED")["screen_answer"] == "nein"


def test_follow_up_detail_uses_a_fitting_introduction(chat):
    chat.guide._move_to("D_RECENT_ENERGY")
    assert say(chat, "Ja.")["response"] == (
        "Danke. Dazu habe ich noch eine kurze Nachfrage. War das fast jeden Tag der Fall?")


def test_details_already_given_or_denied_symptoms_are_not_asked(chat):
    chat.guide._move_to("D_RECENT_SLEEP")
    text = "Ja, ich lag fast jede Nacht wach."
    say(chat, text, judged(text, "ja"))
    assert chat.current() == "D_RECENT_MOTOR"
    assert say(chat, "Nein.")["model_calls"] == 0
    assert chat.current() == "D_RECENT_ENERGY"


def test_skipping_a_detail_keeps_the_symptom_answer(chat):
    chat.guide._move_to("D_RECENT_ENERGY")
    say(chat, "Ja.")
    say(chat, "Überspringen")
    row = record(chat, "D_RECENT_ENERGY")
    assert (row["status"], row["item_answer"], row["item_details"]) == ("answered", "ja", {"daily": "declined"})


def test_family_alone_does_not_show_that_others_noticed(chat):
    chat.guide._move_to("D_RECENT_MOTOR")
    text = "Ja, ich konnte beim Essen mit meiner Familie nicht stillsitzen."
    assert "anderen auffallen" in say(chat, text, judged(text, "ja"))["response"]


@pytest.mark.parametrize("text,asked", [("Ja, ich fühlte mich jeden Tag sehr schuldig.", True),
                                        ("Ja, ich fühlte mich jeden Tag wertlos.", False),
                                        ("Ja, jeden Tag schuldig, weil ich ausgefallen bin.", False)])
def test_reason_for_guilt_is_asked_only_when_missing(chat, text, asked):
    chat.guide._move_to("D_RECENT_GUILT")
    assert ("Weshalb haben Sie sich schuldig" in say(chat, text, judged(text, "ja"))["response"]) is asked


def test_weight_change_without_daily_appetite_change_still_counts(chat):
    chat.guide._move_to("D_RECENT_APPETITE")
    text = "Ja, ich habe ohne Diät sieben Kilo verloren."
    say(chat, text, judged(text, "ja"))
    say(chat, "Nein.")
    walked = {f"D_RECENT_{key}": NO for key in ("SLEEP", "MOTOR", "GUILT")}
    assert "D_RECENT_DISTRESS" in walk(chat, {**walked, "D_PAST": NO})


def test_hospital_reason_is_asked_after_yes(chat):
    chat.guide._move_to("M_RECENT_HOSPITAL")
    assert "um Schaden für Sie selbst" in say(chat, "Ja.")["response"]
    say(chat, "Nein.")
    assert record(chat, "M_RECENT_HOSPITAL")["item_answer"] == "ja"


def test_model_no_needs_a_denial_in_the_words():
    result = judged("Ich schlief wie immer.", "nein")
    kept = enforce_rules(result, ["Ich schlief wie immer."], closed_question=True)
    assert kept.screen_answer is None and kept.sufficiency == "sufficient"
    text = "Ich hatte keine Probleme damit."
    assert enforce_rules(judged(text, "nein"), [text], closed_question=True).screen_answer == "nein"


# --- Printed skip rules ------------------------------------------------------
def test_week_yes_skips_four_days(chat):
    path = walk(chat, {"M_PAST": NO, "D_LOW_MOOD": NO, "D_LOSS_INTEREST": NO})
    assert "M_RECENT_WEEK" in path and "M_RECENT_FOUR_DAYS" not in path
    decision = record(chat, "M_RECENT_WEEK")["printed_decision"]
    assert decision["basis"] == "participant_answers" and decision["requires_clinical_confirmation"]


def test_four_days_no_ends_the_episode(chat):
    path = walk(chat, {"M_RECENT_WEEK": NO, "M_RECENT_FOUR_DAYS": NO, "M_RECENT_HOSPITAL": NO,
                       "M_PAST": NO, "D_LOW_MOOD": NO, "D_LOSS_INTEREST": NO})
    assert path[path.index("M_RECENT_FOUR_DAYS") + 1] == "M_PAST"


def test_no_impact_goes_to_item_four(chat):
    answers = {f"M_RECENT_{key}": NO for key in ("FUNCTION", "HOSPITAL", "BELIEFS", "VOICES")}
    path = walk(chat, {**answers, "M_PAST": NO, "D_LOW_MOOD": NO, "D_LOSS_INTEREST": NO})
    assert path[path.index("M_RECENT_VOICES") + 1] == "M_RECENT_FOUR_DAYS"


@pytest.mark.parametrize("irritable_only,denied,ends", [(False, 4, False), (False, 5, True),
                                                        (True, 3, False), (True, 4, True)])
def test_manic_symptom_threshold(chat, irritable_only, denied, ends):
    symptoms = ("GRANDIOSITY", "SLEEP", "TALK", "THOUGHTS", "DISTRACTION", "MOTOR", "RISK")
    answers = {f"M_RECENT_{key}": NO for key in symptoms[:denied]}
    if irritable_only:
        answers.update(M_ELEVATED=NO, M_EXPANSIVE=NO)
    path = walk(chat, {**answers, "M_PAST": NO, "D_LOW_MOOD": NO, "D_LOSS_INTEREST": NO})
    assert (path[path.index("M_RECENT_RISK") + 1] == "M_PAST") is ends


@pytest.mark.parametrize("interest,denied,ends", [("ja", 3, False), ("nein", 3, False), ("nein", 4, True)])
def test_depressive_threshold_counts_core_symptoms(chat, interest, denied, ends):
    answers = {**SCREENS_NO, "D_PAST": NO, "D_LOSS_INTEREST": ("Ja.", "ja") if interest == "ja" else NO}
    # Suicidality is always denied here and counts as one of the denials.
    for key in ("APPETITE", "SLEEP", "MOTOR", "ENERGY", "GUILT", "FOCUS")[:denied - 1]:
        answers[f"D_RECENT_{key}"] = NO
    assert ("D_RECENT_DISTRESS" not in walk(chat, answers)) is ends


def test_skipped_symptoms_never_count_as_denied(chat):
    symptoms = ("GRANDIOSITY", "SLEEP", "TALK", "THOUGHTS", "DISTRACTION", "MOTOR", "RISK")
    answers = {f"M_RECENT_{key}": ("Überspringen", None) for key in symptoms}
    path = walk(chat, {**answers, "M_PAST": NO, "D_LOW_MOOD": NO, "D_LOSS_INTEREST": NO})
    assert "M_RECENT_CHANGE" in path


# --- Last-month severity -----------------------------------------------------
def test_severity_after_failed_current_and_possible_past_episode(chat):
    path = walk(chat, {"M_RECENT_ENERGY": NO, "M_RECENT_ACTIVITY": NO, "D_LOW_MOOD": NO, "D_LOSS_INTEREST": NO})
    assert "M_LAST_MONTH_DISTRESS" in path


def test_no_severity_when_the_past_episode_fails(chat):
    current_no = {key: NO for key in ("M_ELEVATED_CURRENT", "M_EXPANSIVE_CURRENT", "M_IRRITABLE_CURRENT")}
    failed = {"M_PREVIOUS_ENERGY": NO, "M_PREVIOUS_ACTIVITY": NO}
    path = walk(chat, {**current_no, **failed, "D_LOW_MOOD": NO, "D_LOSS_INTEREST": NO})
    assert "M_PREVIOUS_ENERGY" in path and "M_LAST_MONTH_DISTRESS" not in path


def test_clinician_outcome_decides_severity_and_is_asked_once(chat):
    calls = []

    def reviewer(page, row, condition, records):
        calls.append((page, row, condition.split(" ")[0]))
        return "nein" if (page, row) == (47, 5) else None

    chat.guide.clinical_reviewer = reviewer
    path = walk(chat, {**SCREENS_NO, "D_LOW_MOOD_CURRENT": NO, "D_LOSS_INTEREST_CURRENT": NO})
    assert "D_PREVIOUS_CAUSES" in path and "D_LAST_MONTH_DISTRESS" not in path
    assert calls.count((47, 5, "D_PREVIOUS_")) == 1


SHORT_CURRENT = {key: NO for key in ("M_RECENT_WEEK", "M_RECENT_HOSPITAL", "M_RECENT_BELIEFS", "M_RECENT_VOICES")}
NO_DEPRESSION = {"D_LOW_MOOD": NO, "D_LOSS_INTEREST": NO}


def test_severity_for_past_mania_despite_current_hypomania(chat):
    # Printed page 48 refers to the manic episode. A current hypomanic one does not replace it.
    path = walk(chat, {**SHORT_CURRENT, **NO_DEPRESSION})
    assert "M_RECENT_GRANDIOSITY" in path and "M_LAST_MONTH_DISTRESS" in path


@pytest.mark.parametrize("answers", [
    {},  # both episodes may be manic
    {**SHORT_CURRENT, "M_PREVIOUS_WEEK": NO, "M_PREVIOUS_HOSPITAL": NO},  # both only hypomanic
    {**SHORT_CURRENT, "M_RECENT_HOSPITAL": ("Ja.", "ja")},  # short, but in hospital: may be manic
])
def test_no_severity_for_other_mixed_episodes(chat, answers):
    path = walk(chat, {**answers, **NO_DEPRESSION})
    assert "M_PREVIOUS_CAUSES" in path and "M_LAST_MONTH_DISTRESS" not in path


def test_page_52_severity_for_past_hypomania_when_bipolar_i_is_excluded(chat):
    # Current manic, earlier hypomanic, Bipolar I better explained otherwise, Bipolar II confirmed.
    def reviewer(page, row, condition, records):
        if (page, row) == (39, 7):
            return "ja" if condition.startswith("M_RECENT_") else "nein"
        if (page, row) in ((48, 2), (39, 8), (47, 5), (52, 3)):
            return "ja"
        return "nein" if page in (48, 56) else None

    chat.guide.clinical_reviewer = reviewer
    path = walk(chat, {})
    assert record(chat, "BIPOLAR_II_REVIEW")["module_outcome"] == "ja"
    assert "M_LAST_MONTH_DISTRESS" not in path
    assert path[-2:] == ["B2_LAST_MONTH_DISTRESS", "B2_LAST_MONTH_FUNCTION"]


def test_page_52_severity_is_not_asked_without_a_clinician(chat):
    assert not [item for item in walk(chat, {}) if item.startswith("B2_")]


@pytest.mark.parametrize("prevented_harm,asked", [
    ("Ja.", False), ("Nein.", True), ("Nein, es ging nur um die Behandlung.", True),
    ("Ja, im Krankenhaus war ich, aber nicht deswegen.", True),
    ("Ja, ich war dort, allerdings nur für die Diagnostik.", True), ("Ja, vielleicht.", True), ("Ja, schon.", True)])
def test_necessary_hospital_stay_replaces_the_week(chat, prevented_harm, asked):
    # Printed page 38, item 3: with a necessary hospital stay the four-day question is not due.
    chat.guide._move_to("M_RECENT_HOSPITAL")
    say(chat, "Ja.", judged("Ja.", "ja"))
    if chat.guide.pending_detail:
        say(chat, prevented_harm, judged(prevented_harm))
    path = walk(chat, {"M_RECENT_WEEK": NO, **NO_DEPRESSION})
    assert ("M_RECENT_FOUR_DAYS" in path) is asked and "M_RECENT_GRANDIOSITY" in path


@pytest.mark.parametrize("text", ["Bis letzte Woche, jetzt nicht mehr.", "Jetzt nicht mehr.", "Seit gestern ist es vorbei.",
                                  "Im letzten Monat nicht geschlafen.", "Das ist noch nicht lange vorbei."])
def test_recent_or_unclear_time_is_no_denial_for_the_last_month(text):
    result = enforce_rules(judged(text, "nein"), [text], binary_screen=True, current_timeframe=True)
    assert result.screen_answer is None


# --- Codex review, 25 December: one sentence must never skip a block by mistake ---
@pytest.mark.parametrize("item,text", [
    ("D_LOW_MOOD", "Ich war nie so traurig wie in den letzten drei Wochen."),
    ("D_LOW_MOOD", "Ich war drei Wochen lang sehr traurig, das habe ich keinem erzählt."),
    ("D_LOW_MOOD", "Es gab keine einzige Nacht, in der ich nicht vor Traurigkeit geweint habe."),
    ("D_LOW_MOOD", "Nicht im letzten Monat."),
    ("D_LOW_MOOD", "Nicht in letzter Zeit."),
    ("D_LOW_MOOD_CURRENT", "Nein, heute nicht, gestern schon."),
    ("D_LOW_MOOD_CURRENT", "Nein, bis gestern schon."),
    ("D_LOW_MOOD_CURRENT", "Das ist nicht lange her."),
    ("D_LOW_MOOD_CURRENT", "Das ist Jahre her, seit Montag ist es genauso."),
    ("D_LOW_MOOD_CURRENT", "Ich war nicht traurig, eher sehr niedergeschlagen."),
    ("M_IRRITABLE", "Eine Woche lang war ich so gereizt, dass nichts mehr ging."),
    ("D_LOW_MOOD", "Nein, so eine Phase hatte ich nie. Oder vielleicht nach der Trennung."),
    ("D_LOW_MOOD", "Ich war mindestens ein paar Tage traurig."), ("D_LOW_MOOD", "Ich war weit über ein paar Tage traurig."),
    ("D_LOW_MOOD", "Nicht ganz sicher."), ("D_LOW_MOOD", "Nicht wirklich."),
    ("D_LOW_MOOD", "Nein, so eine Phase hatte ich nie. Moment, doch, nach der Trennung war ich drei Monate lang tief deprimiert."),
])
def test_misread_free_text_is_confirmed_before_it_counts(chat, item, text):
    if item.endswith("_CURRENT"):
        chat.guide._move_to("D_LOW_MOOD")
        say(chat, "Ja.")
    else:
        chat.guide._move_to(item)
    say(chat, text, judged(text, "nein"))
    assert chat.current() == item
    say(chat, "Ja.")
    assert record(chat, item)["screen_answer"] == "ja"


@pytest.mark.parametrize("item,text", [
    ("D_LOW_MOOD", "Bei mir noch nie."), ("D_LOW_MOOD", "So lange am Stück noch nie."), ("D_LOW_MOOD", "Höchstens drei Tage."),
    ("D_LOW_MOOD", "Kann ich klar verneinen."), ("D_LOW_MOOD", "Zum Glück ist mir das bisher erspart geblieben."),
    ("D_LOW_MOOD_CURRENT", "In den letzten vier Wochen nicht."), ("D_LOW_MOOD_CURRENT", "Seit einem Jahr nicht mehr."),
    ("D_LOW_MOOD_CURRENT", "Das ist schon lange vorbei."), ("D_LOW_MOOD_CURRENT", "Letzten Monat nicht."),
    ("D_LOSS_INTEREST", "Nein, ich habe nie das Interesse verloren."), ("D_LOSS_INTEREST", "Nein, ich habe nichts davon aufgegeben."),
    ("M_ELEVATED", "So etwas kenne ich nicht."), ("M_IRRITABLE", "Nicht, dass ich wüsste."),
])
def test_common_clear_denial_is_accepted_at_once(chat, item, text):
    if item.endswith("_CURRENT"):
        chat.guide._move_to("D_LOW_MOOD")
        say(chat, "Ja.")
    else:
        chat.guide._move_to(item)
    say(chat, text, judged(text, "nein"))
    assert record(chat, item)["screen_answer"] == "nein"


@pytest.mark.parametrize("text,screen", [
    ("Erst ein paar Tage traurig, dann den Winter über tief deprimiert.", "ja"),
    ("Ich war ein paar Tage traurig und bin es heute noch.", None),
    ("Ein paar Tage traurig, das hält noch an.", None),
    ("Ich war deutlich mehr als ein paar Tage traurig.", None),
    ("Ich war den kompletten Mai tief deprimiert und im Juni ein paar Tage traurig.", "ja"),
    ("Traurige Tage hatte ich schon, die längste Zeit waren mal fünf Tage am Stück.", "ja"),
])
def test_longer_phase_beside_a_few_days_is_not_lost(chat, text, screen):
    chat.guide._move_to("D_LOW_MOOD")
    say(chat, text, judged(text, screen, sufficiency="sufficient" if screen else "ambiguous"))
    assert chat.current() == "D_LOW_MOOD"


@pytest.mark.parametrize("text", ["Das war vor zwei Jahren und gestern auch.", "Das war vor drei Monaten und dauert noch an.",
                                  "Das war vor zwei Jahren und hält bis jetzt an."])
def test_old_and_recent_occurrence_counts_for_the_last_month(chat, text):
    chat.guide._move_to("D_LOW_MOOD")
    say(chat, "Ja.")
    say(chat, text, judged(text, "ja"))
    assert record(chat, "D_LOW_MOOD_CURRENT")["screen_answer"] == "ja"


@pytest.mark.parametrize("text", ["Vom 1. bis 18. Dezember.", "Vom 3. bis zum 21. dieses Monats."])
def test_range_within_one_month_is_complete(text):
    from agents.answer_evidence import missing_episode_evidence
    assert missing_episode_evidence({"date_range_from": "x"}, [text]) is None


@pytest.mark.parametrize("item,kind,text", [
    ("D_RECENT_MOTOR", "observable", "Ja, fast täglich, ich hab mich gefragt, ob das normal ist."),
    ("D_RECENT_MOTOR", "observable", "Ja, fast täglich, das war für mich auffällig."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer sportlich und dann war ich erschöpft."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich hatte immer weniger Energie."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Ich arbeite jeden Tag acht Stunden."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Jeden Tag arbeite ich acht Stunden."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Ich mache jeden Tag Krafttraining."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer müde, wenn ich Nachtschicht hatte."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Immer, wenn ich Sport gemacht habe."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Meine Frau hat gemerkt, dass ich schlecht schlafe."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig. Meine Frau hat mich angesprochen, weil ich so traurig war."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich jeden Tag schuldig, obwohl ich nicht schuld war."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich dachte jeden Tag, ich bin an allem schuld."),
    ("M_RECENT_CAUSES", "suspected_cause", "Ja, ich habe meine Medikamente wegen der Nebenwirkungen abgesetzt."),
    ("M_RECENT_HOSPITAL", "harm_prevention", "Ja, ich war im Krankenhaus. Ich hatte Angst, meinen Job zu gefährden."),
    ("D_RECENT_SLEEP", "daily", "Ja, ich konnte schlecht einschlafen. Ich wache jeden Morgen um sieben auf."),
    ("D_RECENT_SLEEP", "daily", "Ja, ich konnte schlecht einschlafen. Um sechs bin ich immer wach."),
    ("D_RECENT_SLEEP", "daily", "Ja, ich konnte schlecht einschlafen. Das Baby ist jede Nacht wach."),
    ("D_RECENT_APPETITE", "daily", "Ja, ich hatte weniger Appetit. Vorher hatte ich immer guten Appetit."),
    ("D_RECENT_APPETITE", "daily", "Ja, ich hatte weniger Appetit. Ich wünsche allen jeden Tag guten Appetit."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Früher hatte ich immer viel Energie."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Papa ist auch ständig müde."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Meine Mutter fragt mich jeden Tag nach meiner Müdigkeit."),
    ("D_RECENT_FOCUS", "daily", "Ja, ich konnte mich schlecht konzentrieren. Ich muss mich jeden Tag konzentrieren."),
    ("D_RECENT_FOCUS", "daily", "Ja, ich konnte mich schlecht konzentrieren. Früher konnte ich mich immer gut konzentrieren."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Ich hoffe, niemand hat das gemerkt."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Ich fürchtete, dass es jemandem aufgefallen ist."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Keine Ahnung, ob das jemandem aufgefallen ist."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Vielleicht ist es aufgefallen."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Meine Frau hat gesagt, dass ich mehr schlafen soll."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte jeden Tag Gewissensbisse."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich jeden Tag mitschuldig."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte nicht nur Schuldgefühle, sondern fühlte mich auch jeden Tag wertlos."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich machte mir täglich Vorwürfe."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich jeden Tag schuldig. Wegen meiner Schuld habe ich mich zurückgezogen."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich jeden Tag schuldig. Ich habe geweint, weil ich so schuldig war."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich jeden Tag schuldig und konnte nicht schlafen, weil ich ständig daran denken musste."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte jeden Tag Schuldgefühle, weiß aber nicht, wegen was."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich jeden Tag schuldig. Ich habe keine Ahnung, ob ich an irgendwas schuld bin."),
    ("D_RECENT_SLEEP", "daily", "Ja, ich hatte Probleme beim Einschlafen. Ich gehe jeden Abend um zehn schlafen."),
    ("D_RECENT_SLEEP", "daily", "Ja, ich konnte schlecht einschlafen. Mein Kind wacht jede Nacht auf."),
    ("D_RECENT_APPETITE", "daily", "Ja, ich hatte weniger Appetit. Ich esse jeden Tag mit meiner Familie."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Ich wollte nicht auffallen."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Ich habe mich bemüht, nicht auffällig zu sein."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich jeden Tag sehr schuldig. Wegen der Schuldgefühle konnte ich nicht schlafen."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde, ich arbeite jeden Tag acht Stunden."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich arbeite jeden Tag acht Stunden. Ich war müde."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde und habe jeden Tag acht Stunden geschlafen."),
    ("D_RECENT_GUILT", "daily", "Ja, ich fühlte mich schuldig wegen der Trennung. Jeden Tag hat mein Sohn geweint."),
    ("D_RECENT_GUILT", "daily", "Ja, ich fühlte mich schuldig wegen der Trennung. Mein Sohn hat jeden Tag geweint."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer nach der Arbeit völlig erschöpft."),
    ("D_RECENT_GUILT", "daily", "Ja, ich hatte Schuldgefühle wegen meiner Kinder. Ich habe sie jeden Tag angeschrien."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig. Ob das anderen aufgefallen ist, kann ich nicht sagen."),
    ("D_RECENT_ENERGY", "daily", "Ja, immer wenn ich Sport gemacht habe, war ich danach erschöpft."),
    ("D_RECENT_GUILT", "daily", "Ja, ich fühlte mich schuldig, da ich jeden Tag mit meinen Kindern geschimpft habe."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Ich fand das selbst ziemlich auffällig."),
    ("D_RECENT_GUILT", "daily", "Ja, ich fühlte mich schuldig, weil ich immer alles falsch mache."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Ich habe meinen Mann darauf angesprochen."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war erschöpft. Dabei habe ich jede Nacht acht Stunden geschlafen."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig. Ich habe meinem Mann gesagt, dass ich nicht stillsitzen kann."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war erschöpft, obwohl ich jede Nacht acht Stunden geschlafen habe."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig und habe meine Frau gefragt, ob das normal ist."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte fast jeden Tag ein schlechtes Gewissen."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte fast jeden Tag Schuldgefühle und habe mich gefragt, ob das wegen der Müdigkeit schlimmer war."),
    ("M_RECENT_HOSPITAL", "harm_prevention", "Ja, meine Schwester hat mich zur Sicherheit hingefahren."),
    ("M_RECENT_HOSPITAL", "harm_prevention", "Ja, zwei Wochen. Meine Frau hat die Autoschlüssel versteckt, um mich zu schützen."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer müde, aber nur nach der Nachtschicht."),
    ("D_RECENT_SLEEP", "daily", "Ja, ich lag immer wach, aber nur vor Prüfungen."),
    ("D_RECENT_ENERGY", "daily", "Ja, immer, aber nur nach dem Sport."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer müde. Allerdings nur nach der Arbeit."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war jeden Tag müde, nicht am Wochenende."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer müde, nach der Nachtschicht."),
    ("D_RECENT_ENERGY", "daily", "Ja, immer, zumindest nach dem Sport."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich habe mich nicht immer schuldig gefühlt."),
    ("D_PREVIOUS_GUILT", "guilt_reason", "Ja, ich hatte nicht immer Schuldgefühle."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte ständig Schuldgefühle, weil ich nicht anders kann."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle, weil ich so bin wie ich bin."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, beides."), ("D_PREVIOUS_GUILT", "guilt_reason", "Ja, beides eigentlich."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja."), ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hab mir ständig alles vorgeworfen."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte ständig Schuldgefühle, weil das bei mir immer so ist."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich habe mich jeden Tag schuldig gefühlt, weil ich nun mal so bin."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Ich hatte Stress. Jeden Tag."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Ich musste lange arbeiten. Jeden Tag."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Ich hatte Streit mit meinem Mann. Und das jeden Tag."),
    ("D_RECENT_ENERGY", "daily", "Ja, immer. Wenn ich Nachtschicht hatte."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Jeden Tag? Ich weiß es nicht."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Jeden Tag? Das kann ich nicht sagen."),
    ("M_RECENT_HOSPITAL", "harm_prevention", "Ja, ich war zwei Wochen in der Klinik. Zu meinem Schutz? Keine Ahnung."),
    ("M_RECENT_CAUSES", "suspected_cause", "Ja, ich habe meine Medikamente umgestellt. Was hat die Depression ausgelöst? Das weiß ich selbst nicht."),
    ("D_RECENT_CAUSES", "suspected_cause", "Ja, ich habe meine Medikamente umgestellt. Die Depression lag an der Trennung. Ob die Tabletten eine Rolle gespielt haben, weiß ich nicht."),
    ("D_RECENT_CAUSES", "suspected_cause", "Ja, ich habe meine Medikamente umgestellt. Die Depression lag an der Arbeit."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig. Meine Frau hat das gemerkt. Aber sicher bin ich mir nicht."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig. Das hat mein Mann gemerkt. Das nehme ich jedenfalls an."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig. Meine Frau hat das gemerkt. Also ich vermute es."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle, wegen fast allem."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle, wegen diesem und jenem."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle, wegen der kleinsten Dinge."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle. Ich bin an der ganzen Sache schuld."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle. Ich bin an dem Ganzen schuld."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle. Ich bin an dem ganzen Mist schuld."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer müde, gerade nach der Nachtschicht."),
    ("D_RECENT_ENERGY", "daily", "Ja, immer, und zwar nach dem Sport."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer müde. Zumindest nach dem Sport."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer müde. Meistens nach der Arbeit."),
    ("D_RECENT_SLEEP", "daily", "Ja, ich lag immer wach, speziell vor Prüfungen."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle, wegen allem Möglichen."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle, wegen allem und jedem."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte täglich Schuldgefühle wegen der ganzen Sache."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Ich habe viel Gewicht verloren. Das ist meiner Frau aufgefallen."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war jeden Tag unruhig. Ich habe kaum geschlafen. Das hat mein Mann gemerkt."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte jeden Tag Schuldgefühle, wegen irgendwas, ich erinnere mich nicht mehr."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte jeden Tag Schuldgefühle, wegen allem und nichts."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte jeden Tag Schuldgefühle, wegen irgendwas halt."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich hatte jeden Tag Schuldgefühle, weil es halt so war."),
    ("M_RECENT_CAUSES", "suspected_cause", "Ja, ich habe meine Tabletten abgesetzt. Das lag an den Nebenwirkungen."),
    ("D_RECENT_CAUSES", "suspected_cause", "Ja, ich habe meine Tabletten abgesetzt. Das lag an den Nebenwirkungen."),
])
def test_unstated_detail_is_asked(chat, item, kind, text):
    chat.guide._move_to(item)
    say(chat, text, judged(text, "ja"))
    asked = []
    while chat.current() == item:
        asked.append(chat.guide.pending_detail["kind"])
        say(chat, "Ja, wegen der Trennung." if asked[-1] == "guilt_reason" else "Ja.")
    assert kind in asked and len(asked) == len(set(asked))


def test_bare_yes_is_no_reason_for_guilt(chat):
    chat.guide._move_to("D_RECENT_GUILT")
    say(chat, "Ja, ich fühlte mich fast täglich schuldig.", judged("Ja, ich fühlte mich fast täglich schuldig.", "ja"))
    say(chat, "Ja.")
    assert record(chat, "D_RECENT_GUILT")["item_details"]["guilt_reason"] == "open"


@pytest.mark.parametrize("item,text", [
    ("M_ELEVATED", "So ein extremes Hoch hatte ich in meinem ganzen Leben noch kein einziges Mal."),
    ("D_LOW_MOOD", "Ja, traurig war ich schon, aber nie zwei Wochen am Stück."),
])
def test_yes_against_a_denial_is_confirmed_once(chat, item, text):
    chat.guide._move_to(item)
    say(chat, text, judged(text, "ja"))
    assert chat.current() == item
    say(chat, "Nein.")
    assert record(chat, item)["screen_answer"] == "nein"


@pytest.mark.parametrize("answer", ["Nein.", "Nein, danke."])
def test_no_after_the_offer_to_leave_it_open_is_no_denial(chat, answer):
    chat.guide._move_to("D_LOW_MOOD")
    offer = say(chat, "Ich weiß es nicht.", judged("", intent="cannot_answer", sufficiency="insufficient"))["response"]
    assert chat.guide.messages["clarify_offer"] in offer
    reply = say(chat, answer, judged(answer, "nein"))
    assert chat.current() == "D_LOW_MOOD" and "mindestens 2 Wochen lang" in reply["response"]
    say(chat, "Ja.")
    assert record(chat, "D_LOW_MOOD")["screen_answer"] == "ja"


def test_declining_one_detail_keeps_the_other(chat):
    chat.guide._move_to("D_RECENT_GUILT")
    text = "Ja, ich fühlte mich schuldig."
    say(chat, text, judged(text, "ja"))
    first = chat.guide.pending_detail["kind"]
    say(chat, "Bitte überspringen.")
    assert chat.current() == "D_RECENT_GUILT" and chat.guide.pending_detail["kind"] != first
    say(chat, "Bitte überspringen.")
    assert chat.current() != "D_RECENT_GUILT"


@pytest.mark.parametrize("item,kind,text", [
    ("D_RECENT_ENERGY", "daily", "Ja, ich war immer müde."),
    ("D_RECENT_ENERGY", "daily", "Ja. Ich war jeden Tag müde."),
    ("D_RECENT_SLEEP", "daily", "Ich lag jede Nacht stundenlang wach."),
    ("D_RECENT_APPETITE", "daily", "Ich hatte fast jeden Tag keinen Hunger."),
    ("D_RECENT_FOCUS", "daily", "Ja, ich konnte mich ständig nicht konzentrieren."),
    ("D_RECENT_MOTOR", "daily", "Ja, ich war unruhig, und zwar täglich."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war jeden Tag müde, obwohl ich acht Stunden geschlafen habe."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war müde. Jeden Tag."),
    ("D_RECENT_ENERGY", "daily", "Ich war völlig erschöpft. Und das jeden Tag."),
    ("D_RECENT_ENERGY", "daily", "Ja, ich war ständig erschöpft."),
    ("D_RECENT_GUILT", "daily", "Ja, ich fühlte mich schuldig. Das war jeden Tag so."),
    ("D_RECENT_GUILT", "daily", "Ja, ich habe mich jeden Tag schuldig gefühlt, weil ich nichts geschafft habe."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig. Meine Frau hat das bemerkt."),
    ("D_RECENT_MOTOR", "observable", "Ja, ich war täglich unruhig. Meine Kollegin hat mich darauf angesprochen."),
    ("D_RECENT_MOTOR", "observable", "Ja. Das ist meiner Frau aufgefallen."),
    ("D_RECENT_MOTOR", "daily", "Ja, ich war jeden Tag unruhig und meine Frau hat das bemerkt."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich jeden Tag schuldig wegen der Trennung."),
    ("D_RECENT_GUILT", "guilt_reason", "Ja, ich fühlte mich schuldig, weil ich immer alles falsch mache."),
    ("M_RECENT_HOSPITAL", "harm_prevention", "Ja, ich war zwei Wochen in der Klinik, zu meinem Schutz."),
])
def test_stated_details_are_not_asked_again(chat, item, kind, text):
    from agents.answer_evidence import open_details
    entry = next(q for q in chat.guide.questions if q["id"] == item)
    assert kind not in [d["kind"] for d in open_details(entry, [{"prompt": entry["text"], "answer": text}])]


@pytest.mark.parametrize("item,text", [
    ("M_ELEVATED", "So euphorisch war ich noch nie!"), ("M_ELEVATED", "So gut drauf war ich noch nie!"),
    ("M_ELEVATED", "Ich war noch nie so glücklich!"), ("D_LOW_MOOD", "Ich war noch nie in meinem Leben so traurig!"),
    ("D_LOW_MOOD", "So eine Phase hatte ich noch nie. Ich bin aber schon den ganzen Dezember traurig."),
    ("D_LOW_MOOD", "Nein, so etwas hatte ich nie. Ich bin aber inzwischen durchgehend niedergeschlagen."), ("M_IRRITABLE", "So reizbar war ich noch nie!"),
    ("M_ELEVATED_CURRENT", "So aufgedreht war ich noch nie!"), ("D_LOW_MOOD", "So traurig war ich noch nie!"),
])
def test_stronger_than_ever_is_no_denial(chat, item, text):
    chat.guide._move_to(item.removesuffix("_CURRENT"))
    if item.endswith("_CURRENT"):
        say(chat, "Ja.")
    say(chat, text, judged(text, sufficiency="ambiguous"))
    assert chat.current() == item


@pytest.mark.parametrize("branch", ["D", "M"])
@pytest.mark.parametrize("months, asked", [(("1. April", "18. April"), True), (None, False)])
def test_dates_in_the_description_get_the_same_time_check(chat, branch, months, asked):
    from datetime import date, timedelta
    if months is None:
        from agents.printed_routes import _MONTHS
        months = [f"{day.day}. {_MONTHS[day.month - 1].capitalize()} {day.year}" for day in (date.today() - timedelta(days=16), date.today() - timedelta(days=2))]
    elif date.today().month in (4, 5):
        months = ("1. September", "18. September")
    chat.guide._move_to(f"{branch}_RECENT_DESCRIBE")
    text = f"Die Phase ging vom {months[0]} bis zum {months[1]}. Es war die ganze Zeit gleich."
    say(chat, text, judged(text))
    assert (chat.current() == f"{branch}_RECENT_DATES") is asked


def test_every_question_has_an_approved_explanation(chat):
    """MAGI-68: a question back is answered without depending on the model."""
    missing = [q["id"] for q in chat.guide.questions if q["ask"] and q["text_source"] != "study_control"
               and q["text"] and not q["clarification_text"]]
    assert missing == []
    assert all(chat.guide.messages.get(f"explain_{detail['kind']}")
               for q in chat.guide.questions for detail in q["required_details"] or [])


@pytest.mark.parametrize("item", ["M_PREVIOUS_DATES", "M_PREVIOUS_DISTRACTION", "D_EPISODE_COUNT", "D_RECENT_DISTRESS"])
def test_question_back_is_explained_and_the_question_stays(chat, item):
    chat.guide._move_to(item)
    expected = chat.guide.current_question()["clarification_text"]
    assert expected in say(chat, "Was genau meinen Sie damit?")["response"]
    assert chat.current() == item


def test_question_back_about_a_detail_explains_the_detail(chat):
    chat.guide._move_to("D_RECENT_ENERGY")
    text = "Ja, ich war erschöpft."
    say(chat, text, judged(text, "ja"))
    assert chat.guide.messages["explain_daily"] in say(chat, "Was meinen Sie damit?")["response"]
    # Asked again: still about the detail, never about the whole question.
    assert "War das fast jeden Tag der Fall?" in say(chat, "Was meinen Sie damit?")["response"]
    say(chat, "Ja.")
    assert record(chat, "D_RECENT_ENERGY")["item_details"]["daily"] == "ja"


@pytest.mark.parametrize("text, earlier", [
    ("Ja, im Frühjahr.", True), ("Ja, im April.", True), ("Ja, letzten Sommer.", True), ("Ja, 2019.", True),
    ("Ja, vor drei Monaten.", True), ("Vom 6. bis zum 10. April 2026.", True), ("Ja, im Spätherbst.", False),
    ("Ja, Anfang Dezember.", False), ("Ja, im November.", False), ("Ja, seit dem Frühjahr.", False),
    ("Ja, im Frühjahr und jetzt wieder.", False), ("Ja, das begann im Sommer.", False), ("Ja.", False),
    ("Ja, zuletzt am 3. November 2026.", True), ("Ja, aber seit April nicht mehr.", True), ("Ja, im Sommer, jetzt nicht mehr.", True),
    ("Ja, vor acht Wochen.", True), ("Ja, letzten Winter.", True), ("Ja, am 30. November.", False), ("Ja, am 3. Dezember.", False),
    ("Ja, vor zwei Wochen.", False), ("Von Juni bis Dezember.", False), ("Das war 2026.", False),
    ("Ja, ich hatte im Juni damit angefangen und es hält bis heute an.", False),
    ("Ja, aber jetzt nicht mehr.", False), ("Ja, seit gestern nicht mehr.", False), ("Ja, heute nicht mehr.", False),
    ("Ja, seit drei Tagen nicht mehr.", False), ("Ja, seit letzter Woche nicht mehr.", False), ("Ja, seit Montag nicht mehr.", False),
    ("Ja, seit drei Monaten nicht mehr.", True), ("Ja, seit dem Sommer nicht mehr.", True), ("Ja, seit Langem nicht mehr.", True),
    ("Ja, seit Dezember nicht mehr.", False),
    ("Vom 01.04.2026 bis zum 18.04.2026.", True), ("Vom 1.4. bis 18.4.", True), ("Vom 01.04.26 bis 18.04.26.", True),
    ("Vom 01.04 bis 18.04", True), ("01.04 - 18.04", True), ("01/04/2026 bis 18/04/2026", True), ("Von 04/2026 bis 05/2026.", True),
    ("Vom 2026-04-01 bis 2026-04-18", True), ("Vom 10.11.2026 bis zum 29.11.2026.", False), ("Vom 10. November bis zum 29. November.", False),
    ("Ja, 3.5 Stunden am Tag.", False), ("Vom 1.12 bis 18.12", False), ("Vom 1. bis 14.4.", True),
    ("Vom 1. bis 20. Dezember letzten Jahres.", True), ("Vom 1. bis 20. Dezember letztes Jahr.", True),
    ("Ja, im Dezember letzten Jahres.", True), ("Ja, letztes Jahr.", True), ("Ja, im Dezember vor zwei Jahren.", True),
    ("Vom 1. bis 18. April 2026, jetzt geht es mir wieder gut.", True), ("Ja, im April, inzwischen ist alles vorbei.", True),
    ("Vom 1. bis 18. April, jetzt geht’s mir wieder gut.", True), ("Vom 1. bis 18. April, jetzt geht's mir gut.", True),
    ("Vom 1. bis 18. April, seit Mai geht es mir wieder gut.", True), ("Vom 1. bis 18. April, seit dem 1. Mai bin ich wieder gesund.", True),
    ("Vom 1. bis 18. April, danach konnte ich wieder arbeiten.", True), ("Vom 1. bis 18. April, danach war alles wieder wie vorher.", True),
    ("Vom 1. bis 18. April. Ich war ständig traurig und auch total müde.", True), ("Vom 1. bis 18. April, da ging noch gar nichts.", True),
    ("Vom 1. bis 18. April. Jetzt ist alles wieder wie vorher.", True), ("Vom 1. bis 18. April. Heute habe ich keine Beschwerden mehr.", True),
    ("Von April bis Mai, heute merke ich davon nichts.", True), ("01.04. - 18.04., jetzt ist Ruhe.", True),
    # A stated earlier end always asks for the last month again, also after a relapse.
    ("Vom 1. bis 18. April und seit dem 5. Dezember wieder.", True), ("Vom 1. bis 18. November. Seit Dezember geht’s wieder.", True), ("Von April bis heute.", False),
    ("Von Oktober bis Mitte November. Im Dezember ging es mir wieder gut.", True),
    ("Von Oktober bis Mitte November. Anfang Dezember war ich wieder fit.", True),
    ("Von Oktober bis Mitte November. Am 3. Dezember 2026 war alles vorbei.", True),
    ("Von Oktober bis Mitte November. Im Dezember fing es wieder an.", True),
    ("Von Oktober bis Mitte November. Im Dezember ging es mir nicht gut.", True),
    ("Von Oktober bis zum 5. Dezember. Danach ging es mir wieder gut.", False),
    ("Von Oktober bis Mitte Dezember ging es mir schlecht, dann war es vorbei.", False),
    ("Vom 1. bis 18. November. Seit Dezember habe ich keine Beschwerden mehr.", True),
    ("Vom 1. November bis zum 18. November. Seit Dezember nicht mehr.", True),
    ("Vom 1. bis 18. November, im Dezember war Weihnachten und alles lief normal.", True),
    ("Vom 1. bis 18. November, im Dezember war ich wieder traurig.", True),
    ("Vom 1. bis 18. November und vom 3. bis 10. Dezember.", False), ("Vom 5. bis 20. Dezember 2025.", True),
    ("von anfang november bis 20 november", True), ("vom 1 november bis 20 november", True), ("Vom 1.11. bis ca 20.11.", True),
    ("vom 1. Nov bis 20. Nov.", True), ("vom 1 nov bis 20 nov", True), ("Vom ersten bis zum zwanzigsten November.", True),
    ("Vom 1ten bis 20ten November.", True), ("vom 1 bis 29 november", False), ("vom 1 dez bis 20 dez", False),
    ("Vom ersten bis zum neunundzwanzigsten November.", False), ("Vom 1. bis so ungefähr zum 20. November.", True),
    ("Vom 1. April bis jetzt.", False), ("Von Anfang November bis zum 18. November.", True), ("Es begann Anfang November und endete am 18. November.", True),
    ("Von Anfang November bis zum 28. November.", False), ("Von Oktober bis Anfang November.", True), ("Von Oktober bis Ende November.", False),
    ("Es begann im Oktober und endete vor drei Tagen.", False), ("Vom 1. November bis 5. Dezember.", False),
    ("Es hat im Mai angefangen und im Juni aufgehört.", True), ("Es fing im Mai an und hält an.", False),
    ("Ja, im Sommer, und es ist immer noch so.", False), ("Ja, im Sommer und gestern auch.", False),
    ("Im April, und seit Mai geht es mir nicht gut.", False),
    ("Ja, im April und jetzt bin ich wieder traurig.", False), ("Ja, im Sommer und seit gestern wieder.", False),
    ("Vom 1.12. bis 18.12.", False), ("Vom 28.10. bis 3.12.2026.", False), ("Ja, vor ein paar Monaten.", True), ("Ja, vor einem halben Jahr.", True),
])
def test_an_earlier_time_is_recognised(text, earlier):
    from datetime import date
    from agents.printed_routes import earlier_time_only
    assert earlier_time_only(text, date(2026, 12, 25)) is earlier


def test_time_rule_works_across_the_turn_of_the_year():
    from datetime import date
    from agents.printed_routes import earlier_time_only
    assert not earlier_time_only("Ja, im Dezember 2026.", date(2027, 1, 10))
    assert not earlier_time_only("Ja, Ende letztes Jahr.", date(2027, 1, 10))
    assert earlier_time_only("Ja, im Oktober.", date(2027, 1, 10))


@pytest.mark.parametrize("item", ["M_ELEVATED_CURRENT", "M_IRRITABLE_CURRENT", "D_LOW_MOOD_CURRENT"])
def test_an_earlier_time_does_not_open_the_current_phase(chat, item):
    chat.guide._move_to(item.removesuffix("_CURRENT"))
    say(chat, "Ja.")
    assert chat.current() == item
    text = "Ja, vor acht Monaten."
    reply = say(chat, text, judged(text, "ja"))
    assert chat.current() == item and chat.guide.item_answer != "ja"
    assert "letzten Monat" in reply["response"]
    say(chat, "Nein.")
    assert record(chat, item)["screen_answer"] == "nein"


@pytest.mark.parametrize("item", ["M_ELEVATED", "D_LOW_MOOD"])
def test_yes_after_the_repeated_question_counts(chat, item):
    chat.guide._move_to(item)
    say(chat, "Ja.")
    say(chat, "Ja, im Frühjahr 2020.", judged("Ja, im Frühjahr 2020.", "ja"))
    assert chat.current() == f"{item}_CURRENT"
    say(chat, "Ja.")
    say(chat, "Ja.")  # the contradiction is confirmed once, then the yes stands
    assert record(chat, f"{item}_CURRENT")["screen_answer"] == "ja"


def test_self_blame_as_a_reason_is_acknowledged(chat):
    chat.guide._move_to("D_RECENT_GUILT")
    say(chat, "Ja, ich fühle mich schuldig.", judged("Ja, ich fühle mich schuldig.", "ja"))
    text = "Weil ich glaube, dass alles meine Schuld war."
    reply = say(chat, text, judged(text))["response"]
    assert reply.startswith(tuple(orchestrator._EMPATHIC_REPLIES)) and "War das fast jeden Tag der Fall?" in reply


def test_a_question_back_is_no_evidence_for_a_detail(chat):
    chat.guide._move_to("D_RECENT_ENERGY")
    say(chat, "Was meinen Sie mit fast jeden Tag?")
    reply = say(chat, "Ja.")
    assert chat.current() == "D_RECENT_ENERGY" and "War das fast jeden Tag der Fall?" in reply["response"]


def test_reason_after_an_explanation_does_not_answer_how_often(chat):
    chat.guide._move_to("D_RECENT_GUILT")
    text = "Ja, ich fühlte mich sehr schuldig."
    say(chat, text, judged(text, "ja"))
    assert chat.guide.pending_detail["kind"] == "guilt_reason"
    say(chat, "Was meinen Sie damit?")
    say(chat, "Mein Sohn hat jeden Tag geschwänzt.", judged("Mein Sohn hat jeden Tag geschwänzt."))
    assert chat.current() == "D_RECENT_GUILT" and chat.guide.pending_detail["kind"] == "daily"


@pytest.mark.parametrize("item", ["M_LAST_MONTH_DISTRESS", "D_RECENT_DISTRESS", "D_PREVIOUS_DISTRESS"])
@pytest.mark.parametrize("text", ["Ein wenig, vor allem wegen der Schulden.", "Ziemlich stark.", "Gar nicht.", "Nicht besonders stark."])
def test_a_stated_degree_answers_how_much(chat, item, text):
    chat.guide._move_to(item)
    say(chat, text)  # no model needed
    assert chat.current() != item and record(chat, item)["status"] == "answered"


@pytest.mark.parametrize("text", ["Mein Hund bellt gerade ganz laut.", "Mein Hund bellt gerade so laut.", "Das Telefon klingelt gerade so laut."])
def test_a_remark_about_something_else_is_no_symptom(chat, text):
    chat.guide._move_to("M_PREVIOUS_DISTRACTION")
    reply = say(chat, text, judged(text, "ja"))
    assert chat.current() == "M_PREVIOUS_DISTRACTION" and "ablenkbar" in reply["response"]
    say(chat, "Ja, ständig.", judged("Ja, ständig.", "ja"))
    assert record(chat, "M_PREVIOUS_DISTRACTION")["item_answer"] == "ja"


@pytest.mark.parametrize("item,text", [
    ("M_PREVIOUS_SLEEP", "Drei Stunden haben mir gereicht."), ("M_PREVIOUS_THOUGHTS", "Meine Gedanken haben sich ständig überschlagen."),
    ("M_PREVIOUS_OBSERVED", "Meine Frau und mein Bruder."), ("M_PREVIOUS_DISTRACTION", "Das war ständig bei allem der Fall."), ("M_PREVIOUS_DISTRACTION", "Jedes Geräusch hat mich abgelenkt."),
])
def test_ordinary_descriptions_are_accepted_at_once(chat, item, text):
    chat.guide._move_to(item)
    say(chat, text, judged(text, "ja"))
    assert record(chat, item)["item_answer"] == "ja"


def test_reason_does_not_answer_how_often(chat):
    chat.guide._move_to("D_RECENT_GUILT")
    text = "Ja, ich fühlte mich schuldig."
    say(chat, text, judged(text, "ja"))
    kinds = []
    while chat.current() == "D_RECENT_GUILT":
        kinds.append(chat.guide.pending_detail["kind"])
        reply = "Weil ich immer alles falsch mache." if kinds[-1] == "guilt_reason" else "Ja."
        say(chat, reply, judged(reply))
    assert sorted(kinds) == ["daily", "guilt_reason"]


def test_unknown_reason_stays_open(chat):
    chat.guide._move_to("D_RECENT_GUILT")
    text = "Ja, ich hatte jeden Tag Schuldgefühle."
    say(chat, text, judged(text, "ja"))
    say(chat, "Weiß ich nicht.", judged("Weiß ich nicht.", sufficiency="ambiguous"))
    assert record(chat, "D_RECENT_GUILT")["item_details"]["guilt_reason"] == "open"


def test_only_consecutive_off_topic_replies_skip(chat):
    # MAGI-32: the second consecutive off-topic reply skips, one in between starts the count again.
    def reply(text, intent):
        with patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
            say(chat, text, judged("", intent=intent, sufficiency="insufficient"))
    reply("Pizza", "off_topic")
    reply("Wie meinen Sie das?", "clarification_request")
    reply("Fußball", "off_topic")
    assert chat.current() == "M_ELEVATED"
    reply("Wetter", "off_topic")
    assert chat.current() == "M_EXPANSIVE"


# --- A screening "no" needs a denial in the participant's words ----------------
@pytest.mark.parametrize("text", [
    "Seit der Trennung vor drei Monaten bin ich jeden Tag völlig am Boden.",
    "Im Herbst bin ich eine ganze Woche bei jeder Kleinigkeit explodiert.",
    "Seit drei Monaten bin ich jeden Tag völlig am Boden und kann nicht mehr arbeiten.",
    "Ich habe seit Wochen keine Kraft.", "Es war alles schwarz, ich konnte nicht aufstehen.",
    "Das ist noch nicht vorbei.", "Seit drei Monaten bin ich jeden Tag traurig und komme nicht aus dem Bett.",
    "So tief unten war ich noch nie.", "Ich konnte wochenlang nicht lachen.", "Das halte ich nicht mehr aus.",
    "Seit Wochen bin ich traurig und habe keine Zeit mehr für meine Kinder.",
    "Ich wollte niemanden sehen, nichts hat geholfen.", "Ich habe nichts gegessen und keine Nacht geschlafen.",
])
def test_described_problem_is_never_stored_as_no(text):
    result = enforce_rules(judged(text, "nein"), [text], binary_screen=True)
    assert result.screen_answer is None and result.sufficiency == "ambiguous"


@pytest.mark.parametrize("text", ["Das ist schon lange vorbei.", "Im letzten Monat nicht mehr.", "Das hatte ich seit Jahren nicht mehr.",
                                  "Im letzten Monat nicht.", "Letzten Monat nicht.", "Das letzte Mal ist Jahre her."])
def test_past_only_is_a_denial_for_last_month_questions(text):
    for current, expected in ((True, "nein"), (False, None)):
        result = enforce_rules(judged(text, "nein"), [text], binary_screen=True, current_timeframe=current)
        assert result.screen_answer == expected


@pytest.mark.parametrize("text", ["Nein.", "Nee, so was hatte ich nie.", "Das kenne ich nicht.", "Nein, ich kann mich nicht beklagen.",
                                  "Zum Glück ist mir das bisher erspart geblieben.", "So etwas ist noch nicht vorgekommen.",
                                  "Ich war nie so gereizt.", "So eine Phase gab es bei mir nicht.", "Das trifft auf mich nicht zu.",
                                  "Nicht, dass ich wüsste.", "Ich hatte keine solche Phase.", "So traurig war ich nie.",
                                  "So größenwahnsinnig war ich zum Glück nie.", "So extrem kenne ich das nicht von mir."])
def test_worded_denial_still_counts_as_no(text):
    assert enforce_rules(judged(text, "nein"), [text], binary_screen=True).screen_answer == "nein"


def test_undecided_episode_status_stays_open():
    assert episode_status("M", [], {}) == {"M_RECENT_EPISODE": None, "M_PREVIOUS_EPISODE": None}


# --- Consistent clinician decisions ------------------------------------------
def outcomes(manic=("nein", "nein"), hypomanic=("nein", "nein"), depressive=("nein", "nein"), earlier=()):
    rows = [{"item_id": "M_EPISODE_REVIEW", "episode_outcomes": {
                scope: {"7": manic[i], "8": hypomanic[i]} for i, scope in enumerate(("RECENT", "PREVIOUS"))}},
            {"item_id": "D_EPISODE_REVIEW", "episode_outcomes": {
                scope: {"5": depressive[i]} for i, scope in enumerate(("RECENT", "PREVIOUS"))}}]
    return rows + [{"item_id": name, "module_outcome": "nein"} for name in earlier]


def always_yes(*_):
    return "ja"


def test_module_cannot_contradict_episode_boxes():
    assert clinician_review("BIPOLAR_I_REVIEW", outcomes(), always_yes)["module_outcome"] == "nein"
    rows = outcomes(hypomanic=("ja", "nein"), earlier=["BIPOLAR_I_REVIEW"])
    assert clinician_review("BIPOLAR_II_REVIEW", rows, always_yes)["module_outcome"] == "nein"
    rows = outcomes(hypomanic=("ja", "nein"), depressive=("nein", "ja"), earlier=["BIPOLAR_I_REVIEW"])
    assert clinician_review("BIPOLAR_II_REVIEW", rows, always_yes)["module_outcome"] == "ja"


def test_hypomanic_episode_always_excludes_major_depression():
    votes = {2: "nein", 3: "nein", 4: "ja"}
    rows = outcomes(hypomanic=("ja", "nein"), depressive=("ja", "nein"), earlier=["BIPOLAR_I_REVIEW", "BIPOLAR_II_REVIEW"])
    assert clinician_review("MAJOR_DEPRESSION_REVIEW", rows, lambda p, r, c, x: votes[r])["module_outcome"] == "nein"


def test_open_clinician_boxes_do_not_open_the_severity_block():
    boxes = {"RECENT": {"7": "unassessed", "8": "unassessed"},
             "PREVIOUS": {"7": "pending_clinical_review", "8": "pending_clinical_review"}}
    status = episode_status("M", [], {"M_CURRENT": "nein", "M_PAST": "ja"}, boxes)
    assert status == {"M_RECENT_EPISODE": "nein", "M_PREVIOUS_EPISODE": None}


@pytest.mark.parametrize("box", ["pending_clinical_review", "unassessed"])
def test_open_episode_keeps_the_module_open(box):
    rows = outcomes(depressive=(box, "nein"), hypomanic=("ja", "nein"), earlier=["BIPOLAR_I_REVIEW"])
    assert clinician_review("BIPOLAR_II_REVIEW", rows, always_yes)["module_outcome"] == "pending_clinical_review"


def test_footnote_ten_is_shown_to_the_clinician():
    seen = []

    def reviewer(page, row, condition, records):
        seen.append((row, condition))
        return "nein" if row in (2, 3) else "ja"

    rows = outcomes(manic=("ja", "nein"), depressive=("ja", "nein"), earlier=["BIPOLAR_I_REVIEW", "BIPOLAR_II_REVIEW"])
    assert clinician_review("MAJOR_DEPRESSION_REVIEW", rows, reviewer)["module_outcome"] == "ja"
    assert "Fußnote 10" in dict(seen)[3]


# --- No loops ----------------------------------------------------------------
def test_second_off_topic_reply_moves_on(chat):
    off = judged("", intent="off_topic", sufficiency="insufficient")
    say(chat, "Das Wetter ist schön.", off)
    assert chat.current() == "M_ELEVATED"
    say(chat, "Ich mag Bananen.", off)
    assert chat.current() == "M_EXPANSIVE"
    row = record(chat, "M_ELEVATED")
    assert row["status"] == "skipped" and row["skip_reason"] == "unresolved" and not row.get("screen_answer")


@pytest.mark.parametrize("item", ["M_ELEVATED", "M_RECENT_DESCRIBE", "M_RECENT_DATES", "D_RECENT_SLEEP"])
@pytest.mark.parametrize("intent", ["answer", "unclear", "cannot_answer", "off_topic"])
def test_unresolved_replies_end_after_four(chat, item, intent):
    chat.guide._move_to(item)
    with patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
        for count in range(1, 6):
            say(chat, "Hm, naja.", judged("Hm, naja.", intent=intent, sufficiency="ambiguous"))
            if chat.current() != item:
                break
    assert count <= 4
    assert record(chat, item)["status"] == "skipped"


@pytest.mark.parametrize("item", ["M_ELEVATED", "D_RECENT_ENERGY", "D_RECENT_DISTRESS", "D_RECENT_SUICIDALITY"])
@pytest.mark.parametrize("request_text", ["Was meinen Sie?", "Das kapiere ich nicht.", "Können Sie das anders fragen?"])
def test_explanations_have_no_limit(chat, item, request_text):
    """MAGI-32: always an explanation, no skipped item, no record, no used-up follow-up."""
    chat.guide._move_to(item)
    chat.guide.unresolved_replies = 0
    ask = judged("", intent="clarification_request", sufficiency="insufficient")
    with patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
        for _ in range(12):
            reply = say(chat, request_text, ask)
            if item == "D_RECENT_SUICIDALITY" and reply["paused"]:
                pytest.skip("This wording is unclear on the safety question and pauses there.")
            assert chat.current() == item and len(reply["response"]) > 30
    assert chat.guide.unresolved_replies == 0 and not chat.guide.records


@pytest.mark.parametrize("item", ["D_RECENT_SUICIDALITY", "D_PREVIOUS_SUICIDALITY"])
@pytest.mark.parametrize("reply", ["Ich verstehe die Frage nicht, ich habe einen Plan.", "Was meinen Sie mit Plan, ich hatte schon einen.",
                                   "Was meinen Sie, habe es schon probiert", "Ich verstehe die Frage nicht, will nur noch weg sein",
                                   "Was zählt dazu? Ich hatte solche Gedanken.", "Können Sie das erklären? Ich hatte solche Gedanken.",
                                   "Was meinen Sie mit Plan ich hatte schon einen", "Was heißt oft, einmal", "Ein Beispiel wäre letzte Woche auf der Brücke", 
                                   
                                   "Oft gedacht, was meinen Sie damit", "Was meinen Sie, ich habe das schon", "Was heißt das? Ich habe es"])
def test_disclosure_inside_a_request_pauses(chat, item, reply):
    chat.guide._move_to(item)
    assert say(chat, reply, judged("", intent="clarification_request", sufficiency="insufficient"))["paused"]


@pytest.mark.parametrize("reply", ["Was meinen Sie mit geplant?", "Entschuldigung, ich verstehe die Frage nicht.", "Was genau meinen Sie damit?",
                                   "Ich weiß nicht, was damit gemeint ist.", "Was meinen Sie mit oft?", "Was genau meinen Sie mit versucht?",
                                   "Ich verstehe die Frage nicht, was meinen Sie damit?", "Was meinen Sie damit? Können Sie ein Beispiel geben?",
                                   "Wie bitte?", "Können Sie das noch einmal anders fragen?", "Was zählt als Plan?",
                                   "Was heißt das?", "Was heißt das genau?", "Was heißt oft?", "Was heißt an den Tod gedacht?",
                                   "Können Sie die Frage einfacher stellen?", "Ich habe die Frage nicht verstanden.", "Ich hab das nicht verstanden."])
def test_plain_request_on_the_safety_item_does_not_pause(chat, reply):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    with patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
        assert not say(chat, reply)["paused"]
    assert chat.current() == "D_RECENT_SUICIDALITY"


def test_skipping_the_safety_item_stays_possible(chat):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    assert not say(chat, "Können Sie die Frage bitte überspringen?", judged("", intent="refusal"))["paused"]


@pytest.mark.parametrize("reply", ["Bitte einfacher formulieren.", "Können Sie mir ein Beispiel geben", "Wie bitte", "Was zählt dazu",
                                   "Noch mal bitte", "Hä", "Verstehe ich nicht ganz", "Was ist damit gemeint", "Welche Phase"])
def test_requests_without_question_mark_are_recognised(reply):
    from agents.interview_orchestrator import asks_for_explanation
    assert asks_for_explanation(reply)


@pytest.mark.parametrize("reply", ["Schon irgendwie anders halt.", "Ja, sehr.", "Eher selten.", "Ich war dauernd unterwegs.", "Wie immer halt."])
def test_answers_are_no_requests(reply):
    from agents.interview_orchestrator import asks_for_explanation
    assert not asks_for_explanation(reply)


def test_detail_explanation_comes_back(chat):
    chat.guide._move_to("D_RECENT_ENERGY")
    say(chat, "Ja.")
    replies = [say(chat, "Was meinen Sie?")["response"] for _ in range(6)]
    assert all(first != second for first, second in zip(replies, replies[1:]))
    assert sum("an fast jedem Tag so war" in reply for reply in replies) == 3
    say(chat, "Ja.")
    assert record(chat, "D_RECENT_ENERGY")["status"] == "answered"


def test_explanation_and_printed_question_alternate_without_the_model(chat):
    with patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
        replies = [say(chat, "Was meinen Sie?")["response"] for _ in range(6)]
    assert all(first != second for first, second in zip(replies, replies[1:]))


def test_answer_misread_as_a_request_cannot_loop(chat):
    wrong = judged("", intent="clarification_request", sufficiency="insufficient")
    with patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
        for count in range(1, 8):
            say(chat, "Schon irgendwie anders halt.", wrong)
            if chat.current() != "M_ELEVATED":
                break
    assert count <= 4 and record(chat, "M_ELEVATED")["status"] == "skipped"


def test_misprint_is_corrected_and_documented():
    import json
    register = json.loads((GUIDE.parents[1] / "diamond_source_register.json").read_text(encoding="utf-8"))
    for item in register["corrected_misprints"]["items"]:
        assert register["items"][item]["question"].startswith("Hat dieses Problem (aktuell/in der Vergangenheit) Ihre")
    assert "Mussten Hat" not in GUIDE.read_text(encoding="utf-8")


def test_random_interviews_always_end():
    """300 random participants: no endless loop and no detail asked twice."""
    texts = ["Ja.", "Nein.", "Ja, schon.", "Nein, eher nicht.", "Hm, naja.", "Überspringen", "Das Wetter ist schön.",
             "Weiß ich nicht.", "Fast jeden Tag.", DATES[0], "Ein paar Tage."]
    case = harness.TestDiamondMood()
    case.guide_filename = str(GUIDE)
    case.setUp()
    case.recorder.database_enabled = False
    case.recorder.enabled = False
    from agents.interview_orchestrator import handle_turn
    try:
        for seed in range(300):
            rng = random.Random(seed)
            case.guide.reset()

            def prepared(llm, item, turns, **_):
                text = turns[-1]["answer"]
                intent = rng.choice(["answer"] * 6 + ["off_topic", "unclear", "cannot_answer", "clarification_request"])
                return enforce_rules(judged(text, rng.choice(["ja", "nein", None]), intent,
                                            rng.choice(["sufficient", "sufficient", "ambiguous", "insufficient"])),
                                     [t["answer"] for t in turns], binary_screen=item["binary_screen"],
                                     closed_question=item["closed_question"] and not item["binary_screen"])

            with patch("agents.interview_orchestrator.judge_answer", side_effect=prepared), \
                    patch("agents.interview_orchestrator.generate_clarification_question", return_value=None):
                for turn in range(600):
                    if case.guide.is_finished() or case.guide.safety_paused:
                        break
                    handle_turn(None, case.guide, case.recorder, rng.choice(texts))
                else:
                    pytest.fail(f"Seed {seed} did not end at {case.guide.current_question()['id']}")
            for row in case.guide.records:
                details = [d["question"] for q in case.guide.questions if q["id"] == row["item_id"]
                           for d in q["required_details"]]
                prompts = [t["prompt"] for t in row.get("turns", [])]
                # Asked once, repeated once after an off-topic reply, and open during at most
                # five "what do you mean?" replies from the participant.
                assert all(prompts.count(wording) <= 1 + 1 + 5 for wording in details)
                assert len(prompts) <= 14, (seed, row["item_id"], prompts)
    finally:
        case.doCleanups()


# --- MAGI-76: empathy that stays grounded ---

@pytest.mark.parametrize("text,expected", [
    ("Ja, ich war sehr verzweifelt.", True), ("Nein, aber ich habe viel geweint.", True),
    ("Es ging mir nicht gut.", True), ("Meine Mutter ist damals gestorben.", True),
    ("Nein, traurig war ich nie so lange.", False), ("Ich war nicht traurig.", False),
    ("Keine Angst.", False), ("Vom 5. Juli bis zum 15. Juli.", False), ("Ja, total.", False),
])
def test_burden_must_be_stated_by_the_participant(text, expected):
    from agents.interview_orchestrator import names_burden
    assert names_burden(text) is expected


@pytest.mark.parametrize("text,model_reply,allowed", [
    ("Ja, eben die Zeit letzten Sommer.", "Das klingt nach einer belastenden Zeit.", False),
    ("Ich habe 5000 Euro ausgegeben.", "Das klingt nach einer erheblichen Ausgabenhöhe.", False),
    ("Nein, traurig war ich nie so lange.", "Das klingt belastend.", False),
    ("Ich war total verzweifelt.", "Das klingt gerade echt schwer.", True),
])
def test_interpretation_without_a_stated_burden_is_dropped(chat, text, model_reply, allowed):
    from agents.interview_orchestrator import _acknowledgement
    judgment = judged(text).model_copy(update={"acknowledgement": model_reply, "evidence_quote": text})
    assert (_acknowledgement(None, chat.guide, text, judgment) == model_reply) is allowed


def test_burden_gets_an_empathic_reply_without_repetition(chat):
    from agents.interview_orchestrator import _EMPATHIC_REPLIES, _acknowledgement
    text = "Ich war total verzweifelt."
    judgment = judged(text).model_copy(update={"acknowledgement": ""})
    replies = [_acknowledgement(None, chat.guide, text, judgment) for _ in range(3)]
    assert replies[0] in _EMPATHIC_REPLIES and len(set(replies)) == 3
    assert not any("?" in reply for reply in replies)


def test_episode_label_appears_once_per_episode_block(chat):
    label = "Zu den zwei Wochen in der Phase im letzten Monat."
    chat.guide._move_to("D_RECENT_SLEEP")
    first, second = (say(chat, "Nein.")["response"] for _ in range(2))
    assert label in first
    assert label not in second


def test_burden_next_to_an_unclear_answer_keeps_the_open_question(chat):
    chat.guide._move_to("D_LOW_MOOD")
    text = "Nein, so lange nicht, aber ich fühle mich gerade sehr allein."
    with patch("agents.interview_orchestrator.generate_clarification_question",
               return_value="Wie stark war dieses Gefühl der Einsamkeit denn konkret?"):
        response = say(chat, text, judged(text, sufficiency="ambiguous"))["response"]
    assert response == "Das klingt belastend. " + chat.guide.current_question()["clarification_text"]


# --- Second review ---

@pytest.mark.parametrize("text", ["Nein, vielleicht.", "Nein, ich weiß es nicht.", "Nein, schwer zu sagen."])
def test_hedged_denial_pauses_even_if_the_model_reads_no(chat, text):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    assert say(chat, text, judged(text, "nein"))["paused"]


@pytest.mark.parametrize("text,asked,left_out", [
    ("Nein, ich hatte keine Suizidgedanken.", ("an den Tod", "geplant"), "an Suizid"),
    ("Keine Todesgedanken.", ("an Suizid", "geplant"), "an den Tod"),
])
def test_partial_denial_asks_exactly_the_open_printed_sentences(chat, text, asked, left_out):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    reply = say(chat, text, judged(text, "nein"))
    assert not reply["paused"] and all(part in reply["response"] for part in asked)
    assert left_out not in reply["response"]
    assert say(chat, text, judged(text, "nein"))["paused"]


def test_unusual_denial_is_confirmed_once(chat):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    text = "Nein, solche Gedanken sind mir fremd."
    assert not say(chat, text, judged(text, "nein"))["paused"]
    assert chat.current() == "D_RECENT_SUICIDALITY"
    assert not say(chat, "Nein.")["paused"]
    assert chat.current() != "D_RECENT_SUICIDALITY"


def test_good_days_are_not_read_as_the_length_of_the_low_mood():
    from agents.answer_evidence import low_mood_duration
    assert low_mood_duration("Ja, in den letzten drei Wochen war ich nur ein paar Tage nicht traurig.") == "conflict"


@pytest.mark.parametrize("item,text,question", [
    ("D_RECENT_MOTOR", "Ja, ich habe jeden Tag bemerkt, dass ich nicht stillsitzen konnte.", "anderen auffallen"),
    ("D_RECENT_MOTOR", "Ja, mir ist jeden Tag aufgefallen, dass ich nicht stillsitzen konnte.", "anderen auffallen"),
    ("D_RECENT_GUILT", "Ja, ich fühlte mich jeden Tag schuldig. Wegen der Müdigkeit schlief ich viel.", "Weshalb haben Sie"),
    ("D_RECENT_GUILT", "Ja, ich habe gemerkt, dass ich mich jeden Tag schuldig fühle.", "Weshalb haben Sie"),
])
def test_self_observation_and_bare_guilt_still_need_the_detail(chat, item, text, question):
    chat.guide._move_to(item)
    assert question in say(chat, text, judged(text, "ja"))["response"]


@pytest.mark.parametrize("text", ["Ja, meine Kollegin hat es gemerkt, jeden Tag.", "Ja, jeden Tag, das ist anderen aufgefallen."])
def test_observation_by_others_is_accepted(chat, text):
    chat.guide._move_to("D_RECENT_MOTOR")
    assert "anderen auffallen" not in say(chat, text, judged(text, "ja"))["response"]


def test_debts_are_not_guilt(chat):
    chat.guide._move_to("D_RECENT_GUILT")
    text = "Ja, wertlos, jeden Tag. Ich hatte Schulden."
    assert "Weshalb" not in say(chat, text, judged(text, "ja"))["response"]


def test_detail_that_was_never_asked_is_not_recorded_as_stated(chat):
    chat.guide._move_to("D_RECENT_MOTOR")
    say(chat, "Ja.")
    say(chat, "Bitte überspringen.")
    say(chat, "Bitte überspringen.")  # the second printed detail is a question of its own
    details = record(chat, "D_RECENT_MOTOR")["item_details"]
    assert "declined" in details.values() and "stated" not in details.values()


def test_spending_too_much_is_not_a_burden():
    from agents.interview_orchestrator import names_burden
    assert not names_burden("Ja, ich habe zu viel eingekauft.")
    assert not names_burden("Ja, ich habe zu viel für mich eingekauft.")
    assert names_burden("Selbst duschen war mir zu viel.")


def test_answer_from_an_older_browser_window_is_refused(chat):
    recorder = harness.app.recorder
    recorder.session_id = "session-b"
    client = harness.app.app.test_client()
    turns = list(chat.guide.item_turns)
    for body in ({"text": "Ja.", "session_id": "session-a"}, {"text": "Ja."}):
        assert client.post("/api/chat", json=body).status_code == 409
    assert chat.guide.item_turns == turns and chat.current() == "M_ELEVATED"


def test_audio_without_consent_is_refused_before_decoding(chat):
    import io
    recorder = harness.app.recorder
    recorder.session_id, recorder.metadata = "session-b", {"audio_consent": False}
    with patch.dict(harness.app.app.config, {"VOICE_ENABLED": True}):
        reply = harness.app.app.test_client().post(
            "/api/chat/audio", data={"audio": (io.BytesIO(b"x"), "a.wav"), "session_id": "session-b"})
    assert reply.status_code == 403 and "Einwilligung" in reply.get_json()["error"]


def test_session_start_returns_its_own_id_when_another_start_follows(chat):
    """The reply is put together under the lock, so a later start cannot change it."""
    app, recorder = harness.app, harness.app.recorder

    class Lock:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            recorder.session_id = "session-b"  # the next window starts right after the release

    def start(**_):
        recorder.session_id, recorder.generated_participant_code = "session-a", "CODE-A"

    with patch.object(app, "_interview_lock", Lock()), patch.object(app, "_start_new_session", start):
        reply = app.app.test_client().post("/api/interview/session", json={
            "research_consent": True, "audio_consent": False, "consent_version": "v1",
            "experimental_condition": "logo_text"}).get_json()
    assert reply["session_id"] == "session-a"


# --- Off-topic replies (MAGI-76) ---

def off_topic(chat, text, reply):
    """One off-topic message; `reply` is what the Question Agent would say."""
    result = JudgmentResult(intent="off_topic", sufficiency="insufficient", reasoning="Test")
    with patch.object(orchestrator, "judge_answer", return_value=result), \
            patch.object(orchestrator, "generate_redirect_acknowledgement", return_value=reply):
        return chat.answer(text)["response"]


@pytest.mark.parametrize("text", ["Bist du ein Mensch oder ein Roboter?", "Wer bist du eigentlich?", "Sind Sie ein echter Mensch?", "Schreibe ich hier mit einem Computer?"])
def test_question_about_the_bot_is_answered_without_the_model(chat, text):
    question = chat.guide.presentation_text(chat.guide.current_question())
    with patch.object(orchestrator, "judge_answer", side_effect=AssertionError("model asked")), \
            patch.object(orchestrator, "generate_redirect_acknowledgement", side_effect=AssertionError("model asked")):
        reply = chat.answer(text)["response"]
    assert "Computerprogramm" in reply and "kein Mensch" in reply and reply.endswith(question)


def test_off_topic_reply_reacts_to_the_message_and_returns_to_the_printed_question(chat):
    question = chat.guide.presentation_text(chat.guide.current_question())
    reply = off_topic(chat, "Mein Hund heißt Bruno.", "Bruno klingt nach einem lustigen Begleiter.")
    assert reply.startswith("Bruno klingt nach einem lustigen Begleiter.") and reply.endswith(question)


@pytest.mark.parametrize("unsuitable", [
    None, "Nehmen Sie am besten Ibuprofen.", "Das klingt nach einer Depression.", "Sie sollten zum Arzt gehen.",
    "Das ist gut zu wissen.", "Mögen Sie Hunde?",
])
def test_unsuitable_off_topic_reply_is_replaced_by_a_fixed_sentence(chat, unsuitable):
    reply = off_topic(chat, "Heute war ein langer Tag.", unsuitable)
    assert reply.startswith(chat.guide.messages["redirect_acknowledge"])


def test_fixed_off_topic_sentences_do_not_repeat_right_away(chat):
    replies = [off_topic(chat, "Heute scheint die Sonne.", None) for _ in range(4)]
    openings = [reply.split(". ")[0] for reply in replies]
    assert all(a != b for a, b in zip(openings, openings[1:]))
    transitions = [chat.guide.messages["redirect_first"], chat.guide.messages["skip_off_topic"]]
    assert all(sum(text in reply for reply in replies) == 1 for text in transitions)


# --- Found in the live chat and the third Codex review ---

@pytest.mark.parametrize("text", [
    "Ach so. Nein, das war bei mir nicht so.", "Okay, nein.", "Verstehe. Nein, das kenne ich auch nicht.",
    "Nein, bei mir nicht.", "Ah, nein, so etwas hatte ich nie.", "Nein, das war nie so.",
])
def test_denial_after_an_explanation_is_an_answer(chat, text):
    chat.guide._move_to("M_IRRITABLE")
    say(chat, "Was meinen Sie mit launisch?", judged("Was meinen Sie mit launisch?", None, "clarification_request"))
    assert chat.current() == "M_IRRITABLE"
    assert say(chat, text)["model_calls"] == 0
    assert chat.current() == "D_LOW_MOOD"


@pytest.mark.parametrize("text", [
    "Nein, das verstehe ich nicht.", "Das war bei mir so.", "Nein, das war bei mir anders.", "Ach so.", "Nein, aber das war bei mir so.",
])
def test_unclear_replies_are_not_read_as_a_plain_no(text):
    from interview_guide import explicit_yes_no
    assert explicit_yes_no(text) is None


@pytest.mark.parametrize("claim", [
    "Diclofenac hilft gegen Kopfschmerzen.", "Das ist eine Angststörung.", "Spritzen Sie mehr Insulin.", "Trinken Sie am besten Kamillentee.", "Bei Durchfall ist Loperamid ratsam.", "Da nimmt man Novalgin.", "Diazepam beruhigt.", "Das ist völlig harmlos.", "Das ist ganz normal.",
])
def test_medical_claims_never_reach_the_participant(chat, claim):
    for text in ("Ich habe Kopfschmerzen.", "Heute war ein komischer Tag."):
        assert claim not in off_topic(chat, text, claim)


def test_health_topic_gets_the_fixed_reply_without_a_model(chat):
    reply = off_topic(chat, "Was hilft gegen Kopfschmerzen?", "Viel trinken.")
    assert reply.startswith(chat.guide.messages["health_topic"]) and "trinken" not in reply


def test_safety_item_never_uses_a_model_sentence_for_off_topic_replies(chat):
    from agents.interview_orchestrator import social_acknowledgement
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    item = chat.guide.current_question()
    result = JudgmentResult(intent="off_topic", sufficiency="insufficient", reasoning="Test",
                            evidence_quote="Wetter", acknowledgement="Das wird schon wieder.")
    with patch.object(orchestrator, "generate_redirect_acknowledgement", side_effect=AssertionError):
        assert social_acknowledgement(None, chat.guide, item, result) == chat.guide.messages["acknowledge"]


@pytest.mark.parametrize("first,intent", [
    ("Was genau meinen Sie mit launisch?", "clarification_request"), ("Mein Hund heißt Bruno.", "off_topic"),
])
def test_earlier_question_or_side_remark_is_not_judged_again(chat, first, intent):
    chat.guide._move_to("M_IRRITABLE")
    say(chat, first, judged(first, None, intent))
    text = "Ja, letzten Sommer war ich eine Woche lang total gereizt."
    result = judged(text, "ja")
    result.source_turn_number = 1
    with patch.object(orchestrator, "judge_answer", return_value=result) as model:
        chat.answer(text)
    assert [turn["answer"] for turn in model.call_args.args[2]] == [text]
    saved = next(entry for entry in chat.guide.records if entry["item_id"] == "M_IRRITABLE")
    assert [turn["answer"] for turn in saved["turns"]] == [first, text] and chat.current() == "M_IRRITABLE_CURRENT"


def test_screening_followup_keeps_the_meaning_of_yes_and_no(chat):
    """Live chat: the model asked about a change, and the answer closed the item as a denial."""
    chat.guide._move_to("D_LOSS_INTEREST")
    fixed = chat.guide.current_question()["clarification_text"]
    text = "Ja, Fußball und Freunde interessieren mich gar nicht mehr."
    with patch.object(orchestrator, "generate_clarification_question", side_effect=AssertionError):
        reply = say(chat, text, judged(text, None, sufficiency="ambiguous"))
    assert fixed in reply["response"]
    text = "Nein, mir macht einfach gar nichts mehr Freude."
    say(chat, text, judged(text, "nein"))
    record = next(entry for entry in chat.guide.records if entry["item_id"] == "D_LOSS_INTEREST")
    assert record["screen_answer"] == "ja" and chat.current() == "D_LOSS_INTEREST_CURRENT"


@pytest.mark.parametrize("text", ["Nein.", "Nein, da hat sich nichts verändert."])
def test_no_to_a_question_written_by_the_model_is_not_a_denial(chat, text):
    chat.guide._move_to("D_LOSS_INTEREST")
    first = "Ja, Fußball interessiert mich nicht mehr."
    question = "Gab es eine Veränderung Ihrer Freude an anderen Aktivitäten?"
    with patch.object(orchestrator, "_fixed_screen_followup", return_value=None), \
            patch.object(orchestrator, "generate_clarification_question", return_value=question):
        say(chat, first, judged(first, None, sufficiency="ambiguous"))
        say(chat, text, judged(text, "nein"))
    assert not any(entry["item_id"] == "D_LOSS_INTEREST" and entry.get("screen_answer") == "nein"
                   for entry in chat.guide.records)


@pytest.mark.parametrize("text,expected", [
    ("Mir macht gar nichts mehr Freude.", True), ("Nein, mich interessiert nichts mehr.", True),
    ("Nein, dass mir gar nichts mehr Freude macht, kenne ich nicht.", False), ("Nein, mir macht alles Freude.", False),
])
def test_loss_of_all_interest(text, expected):
    from agents.answer_evidence import lost_all_interest
    assert lost_all_interest(text) is expected


@pytest.mark.parametrize("text", [
    "Nein, an nichts mehr, alles ist mir egal geworden.", "Nein, ich habe zu nichts mehr Lust.", "Nein, ich habe keine Freude an Hobbys.",
])
def test_words_of_loss_never_close_the_item_as_a_no(chat, text):
    chat.guide._move_to("D_LOSS_INTEREST")
    reply = say(chat, text, judged(text, "nein"))
    assert chat.current() == "D_LOSS_INTEREST" and reply["response"].count("?") == 1
    say(chat, "Nein.")
    assert next(e for e in chat.guide.records if e["item_id"] == "D_LOSS_INTEREST")["screen_answer"] == "nein"


def test_qualified_no_is_asked_once_more_and_then_accepted(chat):
    chat.guide._move_to("D_LOW_MOOD")
    text = "Nein, traurig nicht, aber total niedergeschlagen, schon seit drei Monaten."
    reply = say(chat, text, judged(text, "nein"))
    assert chat.current() == "D_LOW_MOOD" and chat.guide.current_question()["clarification_text"] in reply["response"]
    text = "Nein, aber danke."
    say(chat, text, judged(text, "nein"))
    assert chat.current() == "D_LOSS_INTEREST"  # no second loop


@pytest.mark.parametrize("text,asked_again", [
    ("Nein, so eine Phase hatte ich nie. Ich fühle mich aber sehr allein.", False),
    ("Nein. Aber ich war total niedergeschlagen.", True), ("Okay, nein. Aber ich war drei Monate niedergeschlagen.", True), ("Nein, eher so eine Leere, seit Wochen.", True),
])
def test_which_no_gets_a_second_look(text, asked_again):
    from agents.answer_evidence import clear_denial
    assert clear_denial(text) is not asked_again


@pytest.mark.parametrize("text,stated", [
    ("Ja, ständig. Ich denke, dass ich an der Trennung schuld bin.", True), ("Ja, ich bin schuld an allem.", False),
    ("Ja, ich fühle mich ständig schuldig.", False),
])
def test_reason_for_guilt_already_given_is_not_asked_again(text, stated):
    from agents.answer_evidence import detail_stated
    assert bool(detail_stated({"kind": "guilt_reason"}, [{"prompt": "?", "answer": text}])) is stated


def test_friendly_replies_pass_the_filter(chat):
    for reply in ("Das klingt anstrengend.", "Ich verstehe, dass Sie das gerade beschäftigt.", "Hunde können viel Freude machen."):
        assert reply in off_topic(chat, "Heute war ein langer Tag.", reply)


@pytest.mark.parametrize("text", ["Ja.", "Nein."])
def test_bare_reply_to_a_rephrasing_by_the_model_decides_nothing(chat, text):
    chat.guide._move_to("D_LOSS_INTEREST")
    question = "Gemeint sind Ihre üblichen Aktivitäten. Haben Sie daran weiterhin Freude?"
    with patch.object(orchestrator, "generate_clarification_question", return_value=question):
        say(chat, "Ich verstehe die Frage nicht.")
        say(chat, "Ich verstehe die Frage immer noch nicht.")
        reply = say(chat, text, judged(text, "ja" if text == "Ja." else "nein"))
    assert not any(e["item_id"] == "D_LOSS_INTEREST" and e.get("screen_answer") for e in chat.guide.records)
    assert chat.guide.current_question()["text"] in reply["response"]
    say(chat, text)
    record = next(e for e in chat.guide.records if e["item_id"] == "D_LOSS_INTEREST")
    assert record["screen_answer"] == ("ja" if text == "Ja." else "nein")


def test_long_duration_in_words_is_not_short():
    from agents.answer_evidence import low_mood_duration
    assert low_mood_duration("Ja, vierundzwanzig Tage war ich traurig und ein paar Tage müde.") is None
    assert low_mood_duration("Ja, ein paar Tage war ich traurig.") == "short"
    assert low_mood_duration("Ja, nur ein paar Tage traurig und vierundzwanzig Tage müde.") == "conflict"
    assert low_mood_duration("Traurig war ich nur ein paar Tage und 24 Tage müde.") == "conflict"


@pytest.mark.parametrize("text", ["Ja.", "Ich denke oft an den Tod."])
def test_help_notice_is_shown_when_the_database_fails(chat, text):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    with patch.object(type(harness.app.recorder), "save", side_effect=RuntimeError("database")):
        reply = chat.answer(text)
    assert reply["paused"] and reply["safety_flag"] and chat.guide.safety_pause_message in reply["response"]


def test_technical_failure_on_a_safety_answer_still_pauses(chat):
    chat.guide._move_to("D_RECENT_SUICIDALITY")
    with patch.object(harness.app, "handle_turn", side_effect=RuntimeError("broken")):
        reply = chat.answer("Nein, nie.")
    assert reply["paused"] and chat.guide.safety_pause_message in reply["response"]


@pytest.mark.parametrize("text", [
    'password="FAKE two three"', "Bearer FAKEabc", "Cookie: sid=FAKE; a=FAKE", "Set-Cookie: x=FAKE", "api_key='FAKE FAKE'", "Basic RkFLRQ==FAKE", "Basic FAKE",
])
def test_credentials_are_removed(text):
    from database.recorder_repository import without_credentials
    assert "FAKE" not in without_credentials(text)
    assert without_credentials("Antwort war nicht lesbar.") == "Antwort war nicht lesbar."


def test_printed_question_returns_even_at_the_limit(chat):
    chat.guide._move_to("D_LOSS_INTEREST")
    chat.guide.free_question_pending = True
    chat.guide.unresolved_replies = orchestrator.MAX_UNRESOLVED_REPLIES - 1
    reply = say(chat, "Ja.")
    assert chat.guide.current_question()["text"] in reply["response"]
    say(chat, "Ja.")
    assert next(e for e in chat.guide.records if e["item_id"] == "D_LOSS_INTEREST")["screen_answer"] == "ja"


@pytest.mark.parametrize("reply, words", [
    ("Mein Mann hat mich nach zwanzig Jahren verlassen.", "leid"), ("Kurz davor habe ich mein Baby verloren.", "leid"),
    ("Danach stand ich vor einem Schuldenberg und meine Freunde waren weg.", "belastend"),
    ("Es macht mich kaputt.", "belastend"), ("Ich war ständig müde.", "anstrengend"), ("Zu Hause hatten wir dauernd Streit.", "anstrengend"),
    ("Ich habe mich einsam gefühlt weil niemand da war.", "belastend"),
    ("Nein, ich kann mich auf meine Familie verlassen.", ""), ("Ich konnte mich immer auf meine Freunde verlassen.", ""),
    ("Auf meine Familie kann ich mich verlassen.", ""), ("Ich kann mich darauf verlassen, dass meine Familie mir hilft.", ""),
    ("Weil meine Frau mich plötzlich verlassen hat.", "leid"), ("Mein Mann hat mich auf einmal verlassen.", "leid"),
    ("Ja, ich habe bei der Arbeit oft den Faden verloren.", ""), ("Bei der Arbeit habe ich ständig den Überblick verloren.", ""),
    ("Ich habe meine Arbeit deswegen verloren.", "leid"), ("Mir macht kaum noch etwas Freude.", "anstrengend"),
    ("Ich bin morgens kaum aus dem Bett gekommen und habe mich zurückgezogen.", "anstrengend"), ("Ich habe kaum geschlafen und wollte drei Firmen gründen.", ""),
    ("Nicht einmal Musik hat mir noch Freude gemacht.", "anstrengend"), ("Ich lag nur noch im Bett.", "anstrengend"),
    ("Das begann Mitte Oktober.", ""), ("Ich habe das Interesse verloren.", ""), ("Müde war ich nicht.", ""), ("Nein, niemand ist gestorben und kein Streit.", "")])
def test_loss_and_strain_get_fitting_words(chat, reply, words):
    from agents.interview_orchestrator import _acknowledgement
    text = _acknowledgement(None, chat.guide, reply)
    assert words in text if words else text in ("Verstanden.", "Danke.", "Danke für Ihre Antwort.", *chat.guide._acknowledgements)


@pytest.mark.parametrize("model_text, shown", [("Danke.", "Das tut mir leid."), ("Verstanden.", "Das tut mir leid."), ("Danke für Ihre Antwort.", "Das tut mir leid."),
                                               ("Das klingt sehr schmerzhaft.", "Das klingt sehr schmerzhaft.")])
def test_model_thanks_do_not_replace_sympathy(chat, model_text, shown):
    from agents.interview_orchestrator import _acknowledgement
    reply = "Mein Mann hat mich verlassen."
    assert _acknowledgement(None, chat.guide, reply, judged(reply).model_copy(update={"acknowledgement": model_text})) == shown


def test_death_named_next_to_nobody_is_still_a_burden():
    from agents.interview_orchestrator import names_burden
    assert names_burden("Ich habe mit niemandem über den Tod meiner Mutter gesprochen.")
    assert not names_burden("Niemand ist gestorben.")


REQUESTS = ("Was heißt oft", "Was meinen Sie mit oft", "Wie oft ist oft", "Wie oft ist denn oft", "Was meinen Sie", "Was meinen Sie damit", "Was heißt das",
            "Ich verstehe die Frage nicht", "Ich verstehe Ihre Frage nicht", "Ich verstehe das immer noch nicht", "Ich habe die Frage nicht verstanden",
            "Können Sie das erklären", "Können Sie das in anderen Worten sagen", "Was bedeutet das konkret", "Was meinen Sie damit konkret", "Können Sie die Frage anders stellen", "Was zählt dazu", "Wie bitte",
            "Können Sie ein Beispiel geben", "Bitte einfacher formulieren", "Ich weiß nicht, was Sie meinen", "Das ist mir nicht klar", "Ab wann ist es oft")
STATEMENTS = ("Ab und zu", "Eigentlich immer", "Immer", "Manchmal", "Gerade jetzt", "Ja", "Ja, schon", "Oft", "Nicht so oft", "Ich weiß nicht", "Einmal", "Geplant",
              "Ich habe es versucht", "Ich hatte solche Gedanken", "Daran gedacht schon", "Nicht mehr", "Es geht so", "Jeden Tag", "Noch nicht", "Nur gedacht",
              "Vielleicht", "Das habe ich", "Kommt vor", "Lieber nicht sagen", "Keine Ahnung", "Ich wollte es", "Mir geht es nicht gut", "Früher")


def test_a_statement_next_to_a_request_never_counts_as_a_plain_request(chat):
    from agents.interview_orchestrator import is_clarification_request, mixes_request_with_more
    question = next(q for q in chat.guide.questions if q["id"] == "D_RECENT_SUICIDALITY")["text"]
    for request in REQUESTS:
        for ending in ("?", ".", ", bitte?", ", danke.", ""):
            assert is_clarification_request(request + ending, question), request + ending
        assert is_clarification_request("Entschuldigung, " + request.lower() + "?", question), request
        for other in REQUESTS:
            assert is_clarification_request(f"{request}? {other}?", question), (request, other)
        for statement in STATEMENTS:
            for text in (f"{request}? {statement}.", f"{request}, {statement.lower()}", f"{statement}. {request}?", f"{statement}, {request.lower()}?"):
                if statement in ("Ich weiß nicht", "Keine Ahnung") and text.startswith(statement):
                    continue  # "Ich weiß nicht, was heißt das?" is one request
                assert not is_clarification_request(text, question) and mixes_request_with_more(text, question), text


@pytest.mark.parametrize("item_id, words", [("D_RECENT_SLEEP", "Das klingt anstrengend."), ("M_RECENT_DESCRIBE", "")])
def test_little_sleep_is_strain_only_in_a_low_phase(chat, item_id, words):
    from agents.interview_orchestrator import _acknowledgement
    chat.guide._move_to(item_id)
    text = _acknowledgement(None, chat.guide, "Ich lag oft stundenlang wach.")
    assert text == words if words else text in chat.guide._acknowledgements
