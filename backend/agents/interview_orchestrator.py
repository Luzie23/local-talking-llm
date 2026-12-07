"""
INTERVIEW ORCHESTRATOR
========================
Coordinates one participant turn. It is the ONLY component that changes the
interview state (InterviewGuide) — the agents only return proposals/text:

  participant text
     │
     ├─ 0. paused?  → fixed "paused" message (after repeated technical failures)
     ├─ 1. deterministic explicit-skip check (skip_phrases) → refusal, no LLM needed
     ├─ 2. Judgment Agent  → intent + sufficiency (+ provisional rating, evidence)
     │        └─ failure → technical-error path (no advance, no budget used)
     ├─ 3. Navigation Agent → PROPOSED action
     ├─ 4. validate proposal against the guide (budget, transition target)
     ├─ 5. execute:
     │        clarify/rephrase → Question Agent text (validated, fallback) and
     │                           one unit of the clarification budget
     │        advance          → item record "answered", short acknowledgement,
     │                           configured successor
     │        skip             → item record "skipped" + reason, fixed neutral
     │                           message, configured successor
     └─ 6. save the session record

Safety: the keyword safety check runs in app.py BEFORE this function on every
message and is independent of everything here; refusal/clarification handling
can therefore never disable it.

Model/validation failures are kept apart from participant behaviour: they
are logged as system events, the participant is asked to resend, the
clarification budget is not used, and after MAX_CONSECUTIVE_SYSTEM_ERRORS the
interview pauses instead of skipping content.
"""
import re
from dataclasses import dataclass, field

from agents.answer_evidence import missing_episode_evidence
from agents.judgment_agent import JudgmentError, JudgmentResult, judge_answer
from agents.printed_routes import previous_period_only
from agents.navigation_agent import NavigationDecision, decide_next_action
from agents.question_agent import generate_clarification_question, generate_redirect_acknowledgement, validate_question
from interview_guide import explicit_yes_no
from session_record import build_item_record
MAX_CONSECUTIVE_SYSTEM_ERRORS = 3

_GERMAN_CLARIFICATION = re.compile(
    r"\b(?:(?:ich )?versteh(?:e)? (?:die frage|das|es) (?:immer noch |noch )?nich(?:t)?|"
    r"(?:ich )?(?:weiß|weiss) nich(?:t)?[ ,]+was (?:genau |damit |hier )?gemeint ist|"
    r"was (?:genau )?(?:meinen sie|bedeutet das|heißt das|ist (?:damit|hier) gemeint|soll das heißen)|wie (?:genau )?ist das gemeint)\b",
    re.IGNORECASE,
)

LANGUAGE_NAMES = {"de": "German", "en": "English"}

_ALREADY_ANSWERED = re.compile(
    r"ich habe (?:(?:diese|die|deine|ihre) frage |das )?"
    r"(?:doch )?(?:schon|bereits) (?:(?:diese|die|deine|ihre) frage |das )?beantwortet[.!]?",
    re.IGNORECASE,
)
_CLEAR_GERMAN_NO = re.compile(
    r"(?:nein[,.!]?\s+)?(?:"
    r"(?:überhaupt nicht|gar nicht)(?:[.!]\s+so eine phase hatte ich (?:bisher )?(?:noch )?nie)?"
    r"|so eine phase hatte ich (?:bisher )?(?:noch )?nie"
    r"(?:\.\s+meine stimmung war (?:eigentlich )?(?:eher )?(?:selten|nie) "
    r"(?:ungewöhnlich gut|übermäßig gehoben)(?: oder (?:ungewöhnlich gut|übermäßig gehoben))?)?"
    r")[.!]?",
    re.IGNORECASE,
)
_DISTRESS_DEGREE = r"(?:gar nicht|überhaupt nicht|kaum|ein wenig|ein bisschen|mäßig|stark|sehr|sehr stark)"
_DIRECT_DISTRESS = re.compile(
    rf"(?:{_DISTRESS_DEGREE}|(?:das hat|die folgen haben|die beschwerden haben|dieses problem hat) "
    rf"mich (?:im letzten monat )?(?:noch )?{_DISTRESS_DEGREE} belastet)[.!]?",
    re.IGNORECASE,
)


@dataclass
class TurnOutcome:
    """What the application should show after a turn.

    feedback:   acknowledgement / skip notice / error message (may be "")
    next_text:  the next prompt (item, clarification or closing), or None
    next_kind:  "question" | "closing" | None (used for "repeat question")
    trace:      decision details for the console log
    """
    feedback: str
    next_text: str | None
    next_kind: str | None
    trace: dict = field(default_factory=dict)


def is_explicit_skip(answer_text: str, skip_phrases: list[str]) -> bool:
    """
    Deterministic detection of an explicit skip command such as
    "überspringen" or "Bitte überspringen." (exact phrase, optionally with
    "bitte"/"please"). Kept strict on purpose so that ordinary answers
    containing these words are not mistaken for a skip; anything less
    explicit is left to the Judgment Agent (intent "refusal").
    """
    def normalize(text: str) -> str:
        text = re.sub(r"[^\w\s]", " ", text.casefold())
        text = re.sub(r"\b(bitte|please|einfach|lieber|ich möchte|ich will|i want to|let s|lass uns)\b", " ", text)
        return " ".join(text.split())

    answer_text = re.sub(r"^\s*nein[,!.]\s+", "", answer_text, flags=re.IGNORECASE)
    if normalize(answer_text) in skip_phrases:
        return True
    first_sentence = re.split(r"[.!?](?:\s+|$)", answer_text.lstrip(), maxsplit=1)[0]
    return (
        first_sentence.casefold().startswith(("ich möchte ", "ich will ", "darauf ", "diese frage "))
        and normalize(first_sentence) in skip_phrases
    )



def validate_decision(decision, guide):
    # EMSAG: RT01: Allow unlimited clarification, but respect explicit item-level restrictions.
    if decision.action in ("clarify", "rephrase"):
        question = guide.current_question()
        if question is not None and not question.get("allow_clarification", True):
            if guide.literal_delivery:
                raise ValueError("Clarification is disabled for this interview item.")
            return NavigationDecision(
                action="skip",
                skip_reason="unresolved",
                reason="Clarification is disabled for this interview item.",
            )

    if decision.action == "advance":
        return decision.model_copy(
            update={"next_step": guide.next_item_id()}
        )

    if decision.action == "branch":
        raise ValueError("A branch must be resolved by a configured interview guide rule.")

    return decision


def handle_turn(
    llm,
    guide,
    recorder,
    answer_text: str,
    acknowledge=None,
) -> TurnOutcome:  

    """
    Process one participant message for the current item.

    Args:
        llm: The model used by the Judgment and Question Agents.
        guide: InterviewGuide (state; changed only here).
        recorder: SessionRecorder (researcher-only JSON record).
        answer_text: The participant's message.
        acknowledge: Optional callable (prompt_text, answer_text) -> str that
            produces a short acknowledgement after a sufficient answer (the
            existing behavior-profile feedback chain). Falls back to a fixed text.

    Returns:
        TurnOutcome for the application to display.
    """
    item = guide.current_question()
    if item is None:
        return TurnOutcome("", guide.closing_message, "closing", {"action": "finished"})
    if guide.paused:
        return TurnOutcome(guide.messages["paused"], None, None, {"action": "paused"})

    #EMSAG: RT07: what if user wants to end the conversation?
    # Explicit request to end the entire interview.
    normalized_answer = " ".join(
        re.sub(r"[^\w\s]", " ", answer_text.casefold()).split()
    )

    stop_phrases = {
        "de": {
            "ich möchte das gespräch beenden",
            "ich will das gespräch beenden",
            "ich möchte aufhören",
            "ich möchte das interview beenden",
            "beende das gespräch",
        },
        "en": {
            "i want to end the conversation",
            "i want to end the interview",
            "i would like to stop",
            "please end the conversation",
        },
    }

    if normalized_answer in stop_phrases.get(guide.language, set()):
        guide.record_participant_turn(answer_text)
        guide._move_to(None)
        recorder.save()

        return TurnOutcome(
            "Natürlich. Wir beenden das Gespräch hier. Vielen Dank für Ihre Zeit."
            if guide.language == "de"
            else "Of course. We will end the conversation here. Thank you for your time.",
            "",
            "closing",
            {"action": "end_interview"},
        )
    #EMSAG: RT07: what if user wants to end the conversation?
    language = LANGUAGE_NAMES.get(guide.language, "German")
    guide.record_participant_turn(answer_text)

    # 1. Deterministic skip command: honoured even if the model is down.
    judgment = None
    relevance_feedback = ""
    relevance_reason = ""
    evidence_screening = getattr(guide, "evidence_screening", False) is True
    literal = getattr(guide, "literal_delivery", False) is True
    leave_open = re.search(r"(?:^|[,!.]\s*)können wir (?:das|die frage) (?:bitte )?offenlassen[?.!]*$", answer_text.strip(), re.I)
    if is_explicit_skip(answer_text, guide.skip_phrases) or (literal and leave_open):
        decision = NavigationDecision(action="skip", skip_reason="refused",
                                      reason="Explicit skip command (deterministic check).")
    else:
        # 2. Judgment.
        reviewed = guide.source_bound_followups and _ALREADY_ANSWERED.fullmatch(answer_text.strip())
        turns = guide.item_turns
        if reviewed:
            turns = turns[:-1]
            while turns and _ALREADY_ANSWERED.fullmatch(turns[-1]["answer"].strip()):
                turns = turns[:-1]
        reply = turns[-1]["answer"] if turns else ""
        direct_answer = explicit_yes_no(reply)
        if guide.source_bound_followups and _CLEAR_GERMAN_NO.fullmatch(reply.strip()):
            direct_answer = "nein"
        same_screen_prompt = bool(turns) and (
            len(turns) == 1
            or guide.source_bound_followups and (
                guide.pending_kind() == "rephrase"
                or turns[-1]["prompt"] in {
                    guide.presentation_text(item), item["clarification_text"], guide.messages.get("clarify_binary"),
                }
            )
        )
        current_screen = literal and item["binary_screen"] and item["explicit_current_timeframe"]
        conflicting_period = current_screen and (
            (direct_answer == "ja" and any(previous_period_only(turn["answer"]) for turn in turns[:-1]))
            or previous_period_only(reply)
        )
        if literal and guide.language == "de" and _GERMAN_CLARIFICATION.search(reply):
            judgment = JudgmentResult(
                intent="clarification_request", sufficiency="insufficient",
                reasoning="The participant explicitly says the question is unclear.",
            )
        elif conflicting_period:
            if direct_answer != "ja":
                relevance_feedback = "Bitte beziehen Sie sich auf den letzten Monat."
            judgment = JudgmentResult(
                intent="answer", sufficiency="ambiguous", evidence_quote=reply,
                reasoning="A bare affirmation does not resolve an earlier-only timeframe.",
                validation_notes=["The earlier episode and the last month are separate."],
                source_turn_number=len(turns),
            )
        elif (
            item.get("binary_screen")
            and direct_answer
            and same_screen_prompt
        ):
            judgment = JudgmentResult(
                intent="answer",
                sufficiency="sufficient",
                evidence_quote=reply,
                screen_answer=direct_answer if evidence_screening else None,
                reasoning="Direct yes/no answer to the screening question.",
                source_turn_number=len(turns),
            )
        elif (
            item.get("direct_distress_degree") and turns and turns[-1]["prompt"] == guide.presentation_text(item)
            and _DIRECT_DISTRESS.fullmatch(reply.strip())
        ):
            judgment = JudgmentResult(
                intent="answer", sufficiency="sufficient", evidence_quote=reply,
                reasoning="The participant directly stated the degree of distress.",
                source_turn_number=len(turns),
            )
        elif not turns:
            judgment = JudgmentResult(
                intent="cannot_answer", sufficiency="insufficient",
                reasoning="The participant refers to a previous answer, with no prior turn on this item.",
            )
        else:
            try:
                prior = guide.episode_context(item) if guide.source_bound_followups else ""
                if prior:
                    judgment = judge_answer(llm, item, turns, prior_context=prior)
                else:
                    judgment = judge_answer(llm, item, turns)
            except JudgmentError as exc:
                return _technical_failure(guide, recorder, item, str(exc))
        if literal and judgment.intent == "refusal" and not re.search(
            r"\b(?:überspring|auslass|offenlass)\w*|"
            r"\b(?:möchte|mag|will|werde|sage|rede|spreche|antworte|beantworte)\b"
            r"(?:\s+\w+){0,6}\s+(?:nicht|nichts|keine?)\b",
            normalized_answer,
        ):
            judgment = JudgmentResult(
                intent="cannot_answer", sufficiency="insufficient",
                reasoning="No explicit instruction to leave the item unanswered.",
            )
        if literal and item["binary_screen"] and judgment.screen_answer and not (direct_answer and same_screen_prompt):
            # Require explicit confirmation before applying a branch to free narrative.
            judgment.screen_answer = None
            judgment.sufficiency = "ambiguous"
            judgment.validation_notes.append("Awaiting explicit confirmation on the source screen.")
        if literal and judgment.intent == "answer":
            missing = missing_episode_evidence(item, [turn["answer"] for turn in turns])
            if missing:
                relevance_reason, relevance_feedback = missing
                judgment = judgment.model_copy(update={
                    "sufficiency": "ambiguous",
                    "screen_answer": None,
                    "validation_notes": [*judgment.validation_notes, relevance_reason],
                })
        if literal and item["id"].endswith("RECENT_DATES") and previous_period_only(reply):
            judgment.intent = "answer"
            judgment.sufficiency = "ambiguous"
            judgment.validation_notes.append("Dates refer to an earlier episode.")
            relevance_feedback = "Bitte beziehen Sie sich auf die Phase im letzten Monat."
        if reviewed and judgment.intent != "answer":
            judgment = JudgmentResult(
                intent="cannot_answer", sufficiency="insufficient",
                reasoning="The participant referred to an earlier turn that did not resolve this item.",
            )
        # EMSAG: 03.11.2026
        # Persist each Judgment Agent assessment immediately, including assessments before clarification or navigation.
        recorder.record_judgment(item["id"], judgment)

        # 3. Navigation proposal.
        # EMSAG: Select the counter matching the participant's response type.
        if guide.source_bound_followups and judgment.intent == "unclear":
            interaction_kind = "unclear"
        elif judgment.intent in ("off_topic", "unclear"):
            interaction_kind = "redirect"
        elif judgment.intent == "clarification_request":
            interaction_kind = "rephrase"
        elif judgment.intent == "cannot_answer":
            interaction_kind = "gentle"
        else:
            interaction_kind = "clarify"

        decision = decide_next_action(
            intent=judgment.intent,
            sufficiency=judgment.sufficiency,
            clarification_count=guide.current_interaction_count(interaction_kind),
            max_clarifications=guide.max_clarifications(),
            next_step=item.get("next_step"),
        )

    # 4. Validation of the proposal.
    if literal and decision.action == "skip" and decision.skip_reason != "refused":
        decision = NavigationDecision(
            action="clarify",
            question_mode={"cannot_answer": "gentle", "off_topic": "redirect", "unclear": "clarify"}.get(
                judgment.intent, "clarify",
            ),
            reason="The item stays open until it is answered or the participant asks to skip.",
        )

    proposed = decision
    try:
        decision = validate_decision(decision, guide)
    except ValueError as exc:
        return _technical_failure(guide, recorder, item, str(exc))

    trace = {
        "item": item["id"],
        "judgment": judgment.model_dump() if judgment else None,
        "proposed": proposed.model_dump(),
        "executed": decision.model_dump(),
        "clarifications_used": guide.current_clarification_count(),
    }

    # 5. Execution.
    if decision.action in ("clarify", "rephrase"):
        redirect_feedback = ""
        if literal:
            text = _literal_followup(llm, guide, item, decision, judgment, trace, language, relevance_reason)
            if text is None:
                recorder.log_system_event(item["id"], "question_agent_fallback", "No valid reformulation for the current item.")
                recorder.save()
                # Judgment has already been saved. Preserve the active question and its evidence.
                return TurnOutcome(
                    guide.messages["rephrase_unavailable"], None, None, {"action": "rephrase_unavailable"},
                )
        elif guide.source_bound_followups:
            text, redirect_feedback = _source_bound_followup(guide, item, decision, judgment, trace)
        else:
            text = generate_clarification_question(
                llm, item, guide.item_turns,
                judgment.missing_information if judgment else [],
                mode=decision.question_mode or "clarify", language=language,
            )
        # EMSAG: Changed fallback handling to prevent valid Question Agent responses
        # from being overwritten by hardcoded text.
        if guide.source_bound_followups and judgment is not None and judgment.intent == "off_topic":
            acknowledgement = social_acknowledgement(answer_text, guide) if literal else generate_redirect_acknowledgement(
                llm, item, guide.item_turns, language=language,
            ) or guide.messages.get("redirect_acknowledge", guide.messages["acknowledge"])
            redirect_feedback = f"{acknowledgement} {guide.messages['redirect_first']}"
            trace["redirect_count"] = guide.current_interaction_count("redirect") + 1

        if text is None:
            # Deterministic fallback when the Question Agent fails twice.
            recorder.log_system_event(
                item["id"],
                "question_agent_fallback",
                "invalid or failed output",
            )
            #EMSAG: RT02: "anders gefragt:" ist not used anymore
            if decision.question_mode == "rephrase":
                text = (
                    "Ich meine, ob Sie die Frage in Ihren eigenen Worten "
                    "beschreiben können. Was bedeutet das für Sie?"
                    if guide.language == "de"
                    else "I mean, could you describe the question in your own words? "
                        "What does it mean to you?"
                )
            elif decision.question_mode == "redirect":
                text = (
                    "Lassen Sie uns zu meiner Frage zurückkommen: "
                    f"{item['text']}"
                    if guide.language == "de"
                    else "Let us return to my question: "
                        f"{item['text']}"
                )
            elif decision.question_mode == "gentle":
                text = (
                    "Sie können sich gern etwas Zeit nehmen. "
                    "Was fällt Ihnen dazu ein?"
                    if guide.language == "de"
                    else "Take your time. What comes to mind?"
                )
            else:
                text = (
                    item["text"]
                )
            #EMSAG: RT02: "anders gefragt:" ist not used anymore
            trace["question_fallback"] = True
        else:
            trace["question_fallback"] = trace.get("question_source") == "guide_clarification"

        print(
            f"[orchestrator] mode={decision.question_mode}, "
            f"fallback={trace['question_fallback']}, response={text!r}"
        )

        # EMSAG: Changed fallback handling to prevent valid Question Agent responses
        # from being overwritten by hardcoded text.
        # EMSAG: 03.11.2026
        # Record the validated clarification decision; no item transition has occurred.
        kind = decision.question_mode or decision.action
        if literal and item["binary_screen"] and trace.get("question_source") != "guide_probe":
            kind = "rephrase"
        elif guide.source_bound_followups and judgment is not None and judgment.intent == "unclear":
            kind = "unclear"
        if not guide.start_clarification(text, kind=kind):
            return _technical_failure(
                guide, recorder, item, "Failed to start clarification.", event_type="clarification_state_update_failed",
            )
        guide.consecutive_system_errors = 0

        recorder.record_navigation(
            item_id=item["id"],
            proposed=proposed,
            validated=decision,
            executed_next_item_id=None,
        )

        recorder.save()
        if literal and "belastet mich sehr" in answer_text.casefold():
            redirect_feedback = "Das klingt belastend. " + redirect_feedback
        elif literal and "peinlich" in answer_text.casefold():
            redirect_feedback = "Sie müssen sich nicht rechtfertigen. " + redirect_feedback
        return TurnOutcome(relevance_feedback or redirect_feedback, text, "question", trace)

    clarifications_used = guide.current_clarification_count()
    record_start = len(guide.records)
    if decision.action == "advance":
        record = build_item_record(item, list(guide.item_turns), "answered", judgment=judgment,
                                   decision=decision, clarifications_used=clarifications_used)
        feedback = _acknowledgement(acknowledge, guide, answer_text, None if item["safety_relevant"] else judgment)
        next_item = guide.finish_item(record, decision.next_step)
    #EMSAG: RT04: Skip Refusal Conditions were improved
    else:  # skip
        record = build_item_record(
            item,
            list(guide.item_turns),
            "skipped",
            judgment=judgment,
            skip_reason=decision.skip_reason,
            decision=decision,
            clarifications_used=clarifications_used,
        )

        if decision.skip_reason == "refused":
            feedback = guide.messages["skip_refused"]
        elif guide.source_bound_followups and judgment is not None and judgment.intent == "off_topic":
            acknowledgement = social_acknowledgement(answer_text, guide) if literal else generate_redirect_acknowledgement(
                llm, item, guide.item_turns, language=language,
            ) or guide.messages.get("redirect_acknowledge", guide.messages["acknowledge"])
            feedback = f"{acknowledgement} {guide.messages['skip_off_topic']}"
            trace["redirect_count"] = guide.current_interaction_count("redirect") + 1
        elif guide.source_bound_followups:
            feedback = guide.messages[f"skip_{decision.skip_reason}"]
        else:
            feedback = _acknowledgement(acknowledge, guide, answer_text)

        next_item = guide.finish_item(record, guide.next_item_id())
    guide.consecutive_system_errors = 0
    #EMSAG: RT04: Skip Refusal Conditions were improved

    # EMSAG: 03.11.2026
    # Record the actual successor returned by InterviewGuide after the validated transition executes.
    trace["branches"] = [record for record in guide.records[record_start:] if record["status"] == "gate"]
    recorder.record_navigation(
        item_id=item["id"],
        proposed=proposed,
        validated=decision,
        executed_next_item_id=next_item["id"] if next_item is not None else None,
    )

    recorder.save()
    if next_item is None:
        return TurnOutcome(feedback, guide.closing_message, "closing", trace)
    return TurnOutcome(feedback, guide.presentation_text(next_item), "question", trace)


def social_acknowledgement(answer_text, guide):
    words = answer_text.casefold()
    if "gestorben" in words or "beerdigung" in words:
        return "Danke, dass Sie darüber sprechen."
    return guide.messages["redirect_acknowledge"]


def _literal_followup(llm, guide, item, decision, judgment, trace, language, relevance_reason) -> str | None:
    """Explain or clarify the current DIAMOND item without replaying it."""
    turns = guide.item_turns
    heard = [guide.presentation_text(item), *(turn["prompt"] for turn in turns)]
    answers = [turn["answer"] for turn in turns]
    mode = decision.question_mode or "clarify"
    index = judgment.probe_index if judgment and mode == "clarify" else None
    if index and 1 <= index <= len(item["probes"]):
        probe = validate_question(item["probes"][index - 1], item["text"], answers, heard)
        if probe:
            trace.update(question_source="guide_probe", probe_index=index)
            return probe

    # A direct reply to a binary screen must still answer the original criterion.
    # Ask the model for a meaning-preserving explanation rather than a new probe.
    if item["binary_screen"]:
        mode = "rephrase"
    text = generate_clarification_question(
        llm, item, turns, judgment.missing_information if judgment else [],
        mode=mode, language=language,
    )
    if text:
        trace["question_source"] = "question_agent"
        return text

    targeted = {
        "missing_episode_bounds": "Auf welchen ungefähren Zeitraum würden Sie diese Phase eingrenzen?",
        "timeline_without_baseline_comparison": "Wie stark unterschied sich diese Zeit von Ihrem Befinden oder Verhalten sonst?",
    }.get(relevance_reason)
    for candidate in (targeted, item["clarification_text"], *item["clarification_alternatives"]):
        fallback = validate_question(candidate, item["text"], answers, heard)
        if fallback:
            trace["question_source"] = "guide_clarification"
            return fallback
    return None


def _source_bound_followup(guide, item, decision, judgment, trace) -> tuple[str, str]:
    trace["question_source"] = "guide"
    mode = decision.question_mode
    heard = {turn["prompt"] for turn in guide.item_turns}
    if judgment is not None and judgment.intent == "off_topic":
        return guide.presentation_text(item), ""
    if mode == "rephrase":
        if item["clarification_text"] and item["clarification_text"] not in heard:
            return item["clarification_text"], guide.messages["rephrase_intro"]
        key = "clarify_offer" if guide.messages["rephrase_detail"] in heard else "rephrase_detail"
        return guide.messages[key], guide.messages["rephrase_intro"]
    if mode == "clarify" and judgment is not None and judgment.probe_index is not None:
        index = judgment.probe_index
        if 1 <= index <= len(item["probes"]) and item["probes"][index - 1] not in heard:
            trace.update(question_source="guide_probe", probe_index=index)
            return item["probes"][index - 1], guide.messages["clarify_intro"]
    key = "clarify_binary" if item["binary_screen"] else "clarify_detail"
    text = guide.messages[key]
    if text in heard:
        text = guide.messages["clarify_offer"]
    return text, guide.messages["gentle_intro" if mode == "gentle" else "clarify_intro"]


def _default_prefix(guide) -> str:
    """Lead-in for the deterministic fallback reformulation (used only when the
    Question Agent fails twice): the original item is shown again with this prefix."""
    return "Anders gefragt:" if guide.language == "de" else "To put it differently:"

#EMSAG: RT04: not only saying danke but also give more empathy and acknowladgement
def _acknowledgement(acknowledge, guide, answer_text: str, judgment=None) -> str:
    """Return a meaningful acknowledgement without generic thanks alone."""
    if acknowledge is None:
        if guide.language == "de" and any(
            phrase in answer_text.casefold() for phrase in (
                "das belastet mich sehr", "das hat mich sehr belastet",
                "es fällt mir schwer, darüber zu sprechen", "darüber zu sprechen fällt mir schwer",
            )
        ):
            return guide.next_acknowledgement("Das klingt belastend. Danke, dass Sie darüber sprechen.")
        if getattr(guide, "literal_delivery", False) is True:
            return guide.next_acknowledgement()
        candidate = " ".join(judgment.acknowledgement.split()) if judgment and judgment.evidence_quote else ""
        if (
            not candidate or len(candidate) > 160 or any(char in candidate for char in "?[]{}<>")
            or len(re.split(r"(?<=[.!])\s+", candidate)) != 1
            or re.search(
                r"\b(?:diagnose|diagnostiziert|störung|symptom|manie|depression|eindeutig|"
                r"sollten|unbedenklich|beweist|herr/frau)\b|(?:gut|schön) zu hören"
                r"|\bsie (?:haben|hatten|waren|konnten|mussten|berichten|sagen)\b",
                candidate.casefold(),
            )
        ):
            candidate = ""
        return guide.next_acknowledgement(candidate)

    try:
        text = (acknowledge(guide.active_prompt_text(), answer_text) or "").strip()
    except Exception:
        text = ""

    if guide.source_bound_followups and any(
        phrase in text.casefold() for phrase in (
            "gut zu hören", "schön zu hören", "freut mich, dass", "das ist gut",
            "good to hear", "glad to hear", "that's great",
        )
    ):
        text = ""

    # An acknowledgement must not contain a follow-up question.
    if not text or "?" in text:
        text = ""

    # Reject generic thanks as the entire acknowledgement.
    normalized = " ".join(text.casefold().split()).strip(" .!,:;")
    generic_thanks = {
        "danke",
        "vielen dank",
        "danke für ihre antwort",
        "danke für ihre offenheit",
        "thank you",
        "thanks",
        "thank you for your answer",
        "thanks for sharing",
    }

    if normalized in generic_thanks:
        text = ""

    if text:
        return text

    # Use a context-sensitive fallback for clearly emotional disclosures.
    answer_lower = answer_text.casefold()
    emotional_terms = (
        "einsam", "allein", "niemand", "traurig", "tod",
        "gestorben", "hoffnungslos", "wertlos", "misshandelt",
        "gewalt", "verletzt", "verzweifelt",
    )

    if any(term in answer_lower for term in emotional_terms):
        return "Es klingt belastend, was Sie beschreiben."

    return guide.next_acknowledgement()
#EMSAG: RT04: not only saying danke but also give more empathy and acknowladgement


def _technical_failure(guide, recorder, item, detail: str, event_type: str = "judgment_failure") -> TurnOutcome:
    """
    Handle a failed/malformed model response: do not advance, do not spend
    budget, do not keep the unjudged message as evidence; ask to resend;
    pause after repeated failures.
    """
    guide.item_turns.pop()  # the message will be judged again when resent
    guide.consecutive_system_errors += 1
    recorder.log_system_event(item["id"], event_type, detail)
    if guide.consecutive_system_errors >= MAX_CONSECUTIVE_SYSTEM_ERRORS:
        guide.paused = True
        recorder.save()
        return TurnOutcome(guide.messages["paused"], None, None, {"action": "paused", "detail": detail})
    recorder.save()
    repeat = None if guide.source_bound_followups else guide.active_prompt_text()
    return TurnOutcome(guide.messages["system_error"], repeat, "question" if repeat else None,
                       {"action": "system_error", "detail": detail})
