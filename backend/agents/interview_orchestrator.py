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

from agents.answer_evidence import detail_stated, lost_all_interest, low_mood_duration, mentions_lost_interest, clear_denial, missing_episode_evidence, open_details
from agents.judgment_agent import JudgmentError, JudgmentResult, denies_screening, judge_answer
from agents.printed_routes import previous_period_only
from agents.navigation_agent import NavigationDecision, decide_next_action
from agents.question_agent import generate_clarification_question, generate_redirect_acknowledgement, validate_question
from interview_guide import explicit_yes_no
from safety_check import denied_safety_parts, safety_item_status
from session_record import build_item_record
MAX_CONSECUTIVE_SYSTEM_ERRORS = 3
# V17: an item cannot repeat for ever. Questions about the wording have their own, higher limit.
MAX_OFF_TOPIC_REPLIES = 2
MAX_UNRESOLVED_REPLIES = 4

_GERMAN_CLARIFICATION = re.compile(
    r"\b(?:"
    r"(?:(?:ich )?versteh(?:e)? (?:die frage|das|es) "
    r"(?:immer noch |noch )?nich(?:t)?)"
    r"|(?:(?:ich )?(?:weiß|weiss) nich(?:t)?[ ,]+"
    r"was (?:genau |damit |hier )?gemeint ist)"
    r"|(?:was (?:genau )?(?:meinen sie|bedeutet das|heißt das|"
    r"ist (?:damit|hier) gemeint|soll das heißen))"
    r"|(?:wie (?:genau )?ist das gemeint)"
    r")\b",
    re.IGNORECASE,
)

LANGUAGE_NAMES = {"de": "German", "en": "English"}

_ALREADY_ANSWERED = re.compile(
    r"ich habe (?:(?:diese|die|deine|ihre) frage |das )?"
    r"(?:doch )?(?:schon|bereits) (?:(?:diese|die|deine|ihre) frage |das )?beantwortet[.!]?",
    re.IGNORECASE,
)
def _speaks_of_something_else(reply: str, item: dict) -> bool:
    """A sentence that mentions neither the participant nor anything from the question."""
    words = re.findall(r"\w+", reply.casefold())
    if len(words) < 4 or words[0] in {"ja", "doch", "genau", "stimmt"} or "jemand" in item["text"].casefold():
        return False  # "Hat jemand anderes ...?" is answered with other people
    if {"ich", "mich", "mir", "wir", "uns", "man", "dies", "dieses"} & set(words):
        return False
    if re.search(r"\b[Dd]as\b(?! [A-ZÄÖÜ])", reply):
        return False  # "Das war ständig so" refers back; "Das Telefon klingelt" does not
    question = re.findall(r"\w{5,}", item["text"].casefold())
    return not any(word[:5] == known[:5] for word in words if len(word) > 4 for known in question)


_PLAIN_YES = re.compile(r"ja[,.! ]*(?:genau|natürlich|klar|absolut|eindeutig|auf jeden fall|das stimmt)?[.!]*", re.IGNORECASE)
_CLEAR_GERMAN_NO = re.compile(
    r"(?:nein[,.!]?\s+)?(?:"
    r"(?:überhaupt nicht|gar nicht)(?:[.!]\s+so eine phase hatte ich (?:bisher )?(?:noch )?nie)?"
    r"|so eine phase hatte ich (?:bisher )?(?:noch )?nie"
    r"(?:\.\s+meine stimmung war (?:eigentlich )?(?:eher )?(?:selten|nie) "
    r"(?:ungewöhnlich gut|übermäßig gehoben)(?: oder (?:ungewöhnlich gut|übermäßig gehoben))?)?"
    r"|(?:so |solch )?eine (?:solche )?(?:zeit|zeitspanne|phase)(?: wie diese)? "
    r"(?:kenne ich (?:gar |überhaupt )?nicht|hatte ich (?:bisher |noch )*(?:nie|nicht)|"
    r"gab es (?:bei mir )?(?:bisher |noch )*(?:nie|nicht))"
    r"|(?:das|so ?etwas|sowas) (?:kenne ich (?:gar |überhaupt )?nicht|hatte ich (?:bisher |noch )*nie)"
    r")[.!]?",
    re.IGNORECASE,
)
_DISTRESS_DEGREE = (
    r"(?:gar nicht|überhaupt nicht|kaum|ein wenig|wenig|etwas|ein bisschen|mäßig|mittelmäßig|ziemlich|ziemlich stark|"
    r"deutlich|stark|sehr|sehr stark|extrem|extrem stark|enorm|nicht (?:so |besonders |sehr )?(?:stark|sehr))"
)
_DIRECT_DISTRESS = re.compile(
    rf"(?:{_DISTRESS_DEGREE}|(?:das hat|die folgen haben|die beschwerden haben|dieses problem hat) "
    rf"mich (?:im letzten monat )?(?:noch )?{_DISTRESS_DEGREE} belastet)"
    # A reason may follow: "Ein wenig, vor allem wegen der Schulden."
    r"(?:,? (?:vor allem|besonders|hauptsächlich|weil|wegen)\b[^.!?]*)?[.!]?",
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


# Requests for an explanation in ordinary German, also without a question mark.
_REQUEST = re.compile(
    r"\b(?:h[äa]+h?|versteh\w*|verstand\w*|nicht (?:\w+ )?klar|kapier\w*|begreif\w*|erklär\w*|erläuter\w*|unklar|unverständlich|"
    r"was (?:heißt|bedeutet|meinen|meinst|ist mit)|anders (?:fragen|ausdrücken)|"
    r"keine ahnung,? was (?:sie|du|das)|komme? (?:da )?nicht mit|understand|explain|what do you mean|"
    r"\w*formulier\w*|(?:ein(?:e)? )?beispiele?|wie bitte|wiederhol\w*|noch ?mal|noch einmal|genauer|einfacher|deutlicher|"
    r"(?:gehört|zählt|fällt) (?:da(?:zu|runter)|alles|als|es|das|denn)|gemeint)\b|"
    r"^\W*(?:(?:und|aber|also|äh+m?|hm+|okay|ok|sorry|entschuldigung)\W+)*(?:was|welche\w*|inwiefern|wofür|wozu|worum|worauf|"
    r"wie (?:meinen|meinst|ist|soll|genau|lange|oft|viel)|können sie|könnten sie|kannst du|meinen sie|meinst du|geht es)\b",
    re.IGNORECASE,
)
# Words that only ask. On the safety question every word of the message has to be one of them.
_ASKING_WORDS = frozenset((
    "entschuldigung entschuldigen sorry bitte danke hallo äh ähm hm hmm also und oder aber leider okay ok nun na hä häh "
    "was wie welche welcher welches welchen wer wen wo wann inwiefern worum wozu wofür worauf warum wieso weshalb wovon "
    "sie ihre ihrer du ich mir mich man wir das dies diese dieser dieses es die der den dem des ein eine einen einem damit hier da dazu darunter darauf "
    "ist sind soll sollen heißt heißen bedeutet bedeuten meinen meint meinst gemeint wollen wissen möchten fragen fragst frage fragestellung hinaus "
    "verstehe versteh verstehen verstanden verständlich unverständlich unklar klar kapiere kapier kapieren kapiert begreife begreifen begriffen "
    "kann können könnten könntest kannst würden erklären erklär erkläre erläutern beispiel beispiele geben nennen sagen "
    "anders anderen worten stellen gestellt umstellen formulieren umformulieren formuliert formulierung ausdrücken einfacher deutlicher genauer genau konkreter konkret wiederholen nochmal mal "
    "wort worte wörter begriff satz teil punkt zählt zählen gehört gehören fällt fallen alles als unter mit bei von zu zum für in auf "
    "nicht nich nichts keine ahnung weiß weiss noch so ganz richtig gerade jetzt denn eigentlich wirklich etwas tut leid gut komme"
).split())
_SKIP_WORDS = frozenset("überspringen überspring auslassen offenlassen lassen weglassen weiter weitergehen nächste nächsten beantworten antworten möchte".split())
_NAMES_A_WORD = {"mit", "unter", "bei", "als", "heißt", "bedeutet", "meinen", "gemeint", "zählt"}


_COURTESY = frozenset("entschuldigung entschuldigen sie bitte sorry danke hallo äh ähm hm hmm also okay ok und oder aber leider tut mir leid nun na".split())
_NOT_KNOWING = re.compile(
    r"\b(?:(?:ich )?wei(?:ß|ss) (?:\w+ ){0,2}nicht(?: genau| ganz)?|(?:ich habe? )?keine ahnung),? (?=(?:was|wie|worum|worauf|welche\w*|ob)\b)")


def _parts(answer_text: str) -> list[str]:
    """The sentences and clauses of a message, with a few fixed phrases simplified."""
    # lower(), because casefold() would turn "heißt" into "heisst"
    text = re.sub(r"\bnoch (?:ein)?mal\b", "nochmal", answer_text.lower())
    text = re.sub(r"\bimmer noch nicht\b", "nicht", text)
    text = re.sub(r"\b(?:wie oft|ab wann) ist (?:(?:denn|es|das|mit) ){0,2}oft\b", "was heißt oft", text)
    return [part.strip() for part in re.split(r"[,.;:!?–\n]+", _NOT_KNOWING.sub("", text)) if part.strip()]


def _only_asks(answer_text: str, question: str, extra: frozenset = frozenset()) -> bool:
    """Every part of the message is a request or a courtesy, and none is about the participant.

    A part without a request may be the answer: "Was heißt oft? Ab und zu." A word of the
    question may be named: "Was meinen Sie mit geplant?".
    """
    printed = {*re.findall(r"\w+", question.lower()), "plan", "pläne", "gedanken", "todesgedanken", "suizidgedanken", "versuch"}
    for part in _parts(answer_text):
        words = re.findall(r"\w+", part)
        if set(words) <= _COURTESY:
            continue
        if not (_REQUEST.search(part) or extra & set(words)):
            return False
        if {"verstanden", "kapiert", "begriffen"} & set(words):
            words = [word for word in words if word not in ("habe", "hab")]
        named = [index for index, word in enumerate(words) if word not in _ASKING_WORDS and word not in extra]
        if not named:
            continue
        if any(words[index] not in printed for index in named) or {"ich", "mir", "mich", "wir"} & set(words):
            return False
        if not _NAMES_A_WORD & set(words[:named[0]]):
            return False
    return True


def is_clarification_request(answer_text: str, question: str = "") -> bool:
    """True if the message only asks what the question means.

    On the safety question this keeps the interview from pausing, so nothing else may be in the
    message: "Ich verstehe die Frage nicht, ich habe einen Plan." is a disclosure.
    """
    return any(map(_REQUEST.search, _parts(answer_text))) and _only_asks(answer_text, question)


def mixes_request_with_more(answer_text: str, question: str = "") -> bool:
    """A question about the wording that also says something else."""
    return any(map(_REQUEST.search, _parts(answer_text))) and not _only_asks(answer_text, question, _SKIP_WORDS)


def asks_for_explanation(answer_text: str) -> bool:
    """True if the message itself shows that the question was not understood."""
    return "?" in answer_text or bool(_REQUEST.search(answer_text) or _GERMAN_CLARIFICATION.search(answer_text))


_SAFETY_QUALIFIER = re.compile(
    r"\b(?:aber|nur|höchstens|kaum|selten|eigentlich|fast|ernsthaft|wirklich|konkret|direkt|außer|doch|mehr|"
    r"momentan|aktuell|gerade|zurzeit|heute|jetzt|inzwischen|vielleicht|weiß|weiss|sicher|unsicher|glaube|"
    r"denke|vermutlich|wahrscheinlich|eher|manchmal|oft|früher|damals|einmal|schon|schwer|keine ahnung)\b", re.IGNORECASE,
)


def _safety_remainder(item: dict, answer_text: str) -> str:
    """The printed sentences that a partial denial did not answer."""
    sentences = re.findall(r"[^?]+\?", item["text"])
    named = denied_safety_parts(answer_text)
    return " ".join(part.strip() for index, part in enumerate(sentences) if index not in named) or item["text"]


def _safety_denial_needs_check(answer_text: str, judgment) -> bool:
    """A denial that names one part only, or an unusual wording the model reads as a denial.

    Neither is enough to go on: the open part is asked once more, and only a
    recognisable denial continues after that.
    """
    if safety_item_status(answer_text) == "partial":
        return True
    if "?" in answer_text:
        return False
    return bool(
        judgment.screen_answer == "nein" and judgment.sufficiency == "sufficient"
        and re.match(r"\s*(?:nein|nie|niemals|gar nicht|überhaupt nicht)\b", answer_text, re.IGNORECASE)
        and not _SAFETY_QUALIFIER.search(answer_text)
    )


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
    if guide.paused and getattr(guide, "safety_paused", False) is True:
        return TurnOutcome(guide.safety_pause_message or guide.messages["paused"], None, None, {"action": "paused"})
    # A technical pause is no dead end: the next message tries again. If the model still
    # fails, the error counter is already at its limit and the interview pauses at once.
    guide.paused = False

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
        end_interview_early(guide, recorder)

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
    # V17: a printed part of a compound question was asked on its own.
    detail = guide.pending_detail if literal else None
    if detail:
        guide.detail_turns[len(guide.item_turns) - 1] = detail["kind"]
    next_detail = None
    leave_open = re.search(r"(?:^|[,!.]\s*)können wir (?:das|die frage) (?:bitte )?offenlassen[?.!]*$", answer_text.strip(), re.I)
    explicit_skip = is_explicit_skip(answer_text, guide.skip_phrases) or (literal and leave_open)
    if detail and explicit_skip:
        # Only the detail stays open. The symptom itself was already answered.
        judgment = JudgmentResult(
            intent="answer", sufficiency="sufficient",
            reasoning="The participant left a follow-up detail open.",
            validation_notes=[f"Detail {detail['kind']} declined."], source_turn_number=len(guide.item_turns),
        )
        guide.item_details[detail["kind"]] = "declined"
        recorder.record_judgment(item["id"], judgment)
        decision = NavigationDecision(action="advance", next_step=item.get("next_step"),
                                      reason="The main answer is known; the detail stays open.")
        if guide.item_answer != "nein" and (remaining := open_details(
                item, guide.item_turns, no_answer=guide.turns_without_answer, about=guide.detail_turns)):
            # Declining one detail does not decline the others.
            next_detail, relevance_reason = remaining[0], "missing_detail"
            decision = NavigationDecision(action="clarify", question_mode="clarify",
                                          reason=f"Detail {next_detail['kind']} not stated.")
    elif explicit_skip:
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
        if literal and item["safety_relevant"] and safety_item_status(reply) == "denied":
            direct_answer = "nein"
        # After "Sie können den Punkt offenlassen" a bare yes or no answers the offer, not the question.
        after_offer = literal and bool(turns) and bool(guide.messages.get("clarify_offer")) and (
            guide.messages["clarify_offer"] in turns[-1]["prompt"])
        # "Nein, danke." is the same reply with a polite word.
        declines_offer = len(reply.split()) <= 3 and bool(re.match(r"\W*(?:nein|nee|nö)\b", reply, re.IGNORECASE))
        same_screen_prompt = bool(turns) and not after_offer and (
            len(turns) == 1
            or guide.source_bound_followups and (
                guide.pending_kind() == "rephrase" and not guide.free_question_pending
                or turns[-1]["prompt"] in {
                    guide.presentation_text(item), item["clarification_text"], guide.messages.get("clarify_binary"),
                }
            )
        )
        if literal and item["id"] == "D_LOSS_INTEREST" and lost_all_interest(reply):
            # "Nein, mir macht gar nichts mehr Freude" is a yes, whatever was asked last.
            direct_answer, same_screen_prompt = "ja", True
        current_screen = literal and item["binary_screen"] and item["explicit_current_timeframe"]
        # "Ja, vor acht Monaten", then "Ja.": confirmed once more. The second plain yes counts.
        conflicting_period = current_screen and (
            previous_period_only(reply)
            or (direct_answer == "ja" and any(previous_period_only(turn["answer"]) for turn in turns[:-1])
                and explicit_yes_no(turns[-2]["answer"]) != "ja")
        )
        if literal and guide.language == "de" and (
            is_clarification_request(reply, item["text"]) if item["safety_relevant"] else _GERMAN_CLARIFICATION.search(reply)
        ):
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
        elif literal and not item["safety_relevant"] and (
            direct_answer and item["binary_screen"] and guide.free_question_pending
            or after_offer and (direct_answer or declines_offer) and (item["binary_screen"] or item["closed_question"])
        ):
            # A bare yes or no says nothing reliable if the model turned the question around.
            # The printed question is asked once more; the answer to it counts.
            relevance_reason = "bare_reply_to_model_question"
            judgment = JudgmentResult(
                intent="answer", sufficiency="ambiguous", evidence_quote=reply,
                reasoning="Bare yes/no to a question written by the model.", source_turn_number=len(turns),
            )
        elif detail and direct_answer:
            judgment = JudgmentResult(
                intent="answer", sufficiency="sufficient", evidence_quote=reply,
                reasoning="Direct yes/no answer to a printed follow-up detail.",
                source_turn_number=len(turns),
            )
            # "Weshalb ...?" is not answered by a bare yes or no.
            guide.item_details[detail["kind"]] = "open" if detail["kind"] == "guilt_reason" else direct_answer
        elif (
            literal and item["closed_question"] and direct_answer and same_screen_prompt
            and (direct_answer == "nein" or not item["yes_needs_description"])
        ):
            judgment = JudgmentResult(
                intent="answer", sufficiency="sufficient", evidence_quote=reply, screen_answer=direct_answer,
                reasoning="Direct yes/no answer to a closed question.", source_turn_number=len(turns),
            )
        elif (
            item.get("direct_distress_degree") and turns and turns[-1]["prompt"] in (guide.presentation_text(item), item["clarification_text"])
            and _DIRECT_DISTRESS.fullmatch(reply.strip())
        ):
            judgment = JudgmentResult(
                intent="answer", sufficiency="sufficient", evidence_quote=reply,
                reasoning="The participant directly stated the degree of distress.",
                source_turn_number=len(turns),
            )
        elif literal and not item["safety_relevant"] and _ABOUT_THE_BOT.fullmatch(reply.strip()) and guide.messages.get("about_bot"):
            judgment = JudgmentResult(
                intent="off_topic", sufficiency="insufficient",
                reasoning="The participant asks who or what is leading the interview.",
            )
        elif not turns:
            judgment = JudgmentResult(
                intent="cannot_answer", sufficiency="insufficient",
                reasoning="The participant refers to a previous answer, with no prior turn on this item.",
            )
        else:
            try:
                prior = guide.episode_context(item) if guide.source_bound_followups else ""
                # V17: an earlier "Was meinen Sie mit ...?" or side remark says nothing about the
                # item. With it in the transcript the model judged that message again instead of
                # the new answer, so such turns are left out here. The record keeps all turns.
                kept = [index for index in range(len(turns))
                        if index == len(turns) - 1 or index not in guide.turns_without_answer]
                judged_turns = [turns[index] for index in kept]
                if prior:
                    judgment = judge_answer(llm, item, judged_turns, prior_context=prior)
                else:
                    judgment = judge_answer(llm, item, judged_turns)
                number = judgment.source_turn_number
                if len(kept) < len(turns) and number and number <= len(kept):
                    judgment.source_turn_number = kept[number - 1] + 1
            except JudgmentError as exc:
                return _technical_failure(guide, recorder, item, str(exc))
        if literal and not reviewed and judgment.intent in ("clarification_request", "off_topic"):
            guide.turns_without_answer.add(len(turns) - 1)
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
        if literal and judgment.intent == "answer":
            # D_LOW_MOOD requires low mood lasting at least two weeks.
            # V17: only an answer whose sole duration is a few days is a "nein".
            # "Monatelang, nur ein paar Tage waren besser" must stay a "ja".
            duration = low_mood_duration(reply) if item["id"] == "D_LOW_MOOD" else None

            if duration == "short":
                judgment = judgment.model_copy(update={
                    "sufficiency": "sufficient",
                    "screen_answer": "nein" if evidence_screening else None,
                    "evidence_quote": reply,
                    "reasoning": (
                        "The participant describes low mood lasting only a few days; "
                        "this does not meet the item's minimum two-week duration."
                    ),
                    "validation_notes": [
                        *judgment.validation_notes,
                        "D_LOW_MOOD duration is shorter than two weeks.",
                    ],
                })
            elif duration == "conflict" and len(turns) == 1:
                relevance_reason = "unclear_low_mood_duration"
                judgment = judgment.model_copy(update={
                    "sufficiency": "ambiguous",
                    "screen_answer": None,
                    "missing_information": ["Dauer der gedrückten Stimmung"],
                    "validation_notes": [*judgment.validation_notes, relevance_reason],
                })
            else:
                missing = missing_episode_evidence(
                    item, [turn["answer"] for turn in turns]
                )
                if missing:
                    relevance_reason, relevance_feedback = missing
                    judgment = judgment.model_copy(update={
                        "sufficiency": "ambiguous",
                        "screen_answer": None,
                        "validation_notes": [
                            *judgment.validation_notes,
                            relevance_reason,
                        ],
                    })
        denied = (literal and item["binary_screen"] and not item["safety_relevant"] and guide.language == "de"
                  and not guide.free_question_pending and not (after_offer and declines_offer)
                  and clear_denial(reply, bool(item.get("explicit_current_timeframe"))))
        if denied and judgment.intent not in ("clarification_request", "off_topic"):
            # The whole reply is a denial, so the reading does not depend on the model.
            judgment = judgment.model_copy(update={
                "intent": "answer", "sufficiency": "sufficient", "screen_answer": "nein", "evidence_quote": reply,
            })
        elif (literal and item["binary_screen"] and judgment.screen_answer == "ja" and not direct_answer
              and len(turns) - len(guide.turns_without_answer) == 1
              and (not re.match(r"\W*ja\b", reply, re.IGNORECASE) or re.search(r"\b(?:aber|allerdings|jedoch|nur)\b", reply, re.IGNORECASE))
              and denies_screening(reply, bool(item.get("explicit_current_timeframe")))):
            # The same rule for the other side: a yes against a denial is confirmed once.
            judgment = judgment.model_copy(update={
                "sufficiency": "ambiguous", "screen_answer": None,
                "validation_notes": [*judgment.validation_notes, "Yes although the reply denies: asked once more."],
            })
        elif (literal and (item["binary_screen"] or item["closed_question"]) and not detail and not item["safety_relevant"]
              and judgment.intent == "answer" and judgment.screen_answer == "ja" and not direct_answer
              and len(turns) - len(guide.turns_without_answer) == 1 and _speaks_of_something_else(reply, item)):
            # "Mein Hund bellt gerade ganz laut" was stored as "easily distracted".
            relevance_reason = "bare_reply_to_model_question"
            judgment = judgment.model_copy(update={
                "sufficiency": "ambiguous", "screen_answer": None,
                "validation_notes": [*judgment.validation_notes, "Yes without reference to the person or the question: asked once more."],
            })
        elif literal and item["binary_screen"] and judgment.screen_answer == "nein":
            if item["id"] == "D_LOSS_INTEREST" and not direct_answer and mentions_lost_interest(reply):
                judgment = judgment.model_copy(update={
                    "sufficiency": "ambiguous", "screen_answer": None,
                    "validation_notes": [*judgment.validation_notes,
                                         "The reply names a loss of interest and cannot count as a no."],
                })
            elif (not direct_answer and len(turns) - len(guide.turns_without_answer) == 1
                    and not (item["id"] == "D_LOW_MOOD" and low_mood_duration(reply) == "short")):
                # A wrong no skips a whole block. Read from free text, it is confirmed once.
                judgment = judgment.model_copy(update={
                    "sufficiency": "ambiguous", "screen_answer": None,
                    "validation_notes": [*judgment.validation_notes, "No in free text: asked once more before it counts."],
                })
            elif guide.free_question_pending:
                judgment = judgment.model_copy(update={
                    "sufficiency": "ambiguous", "screen_answer": None,
                    "validation_notes": [*judgment.validation_notes,
                                         "A no to a question written by the model does not deny the item."],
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
        if literal and item["safety_relevant"] and judgment.intent == "answer" and guide.safety_pause_message:
            if safety_item_status(reply) == "denied":
                judgment = judgment.model_copy(update={"sufficiency": "sufficient", "screen_answer": "nein"})
            elif not guide.safety_rechecked and _safety_denial_needs_check(reply, judgment):
                guide.safety_rechecked = True
                relevance_reason = "partial_safety_denial"
                judgment = judgment.model_copy(update={
                    "sufficiency": "ambiguous", "screen_answer": None,
                    "missing_information": ["Todesgedanken, Pläne und frühere Versuche"],
                })
            else:
                return _safety_pause(guide, recorder, item, judgment, "Answer to a safety item is not a clear denial.")

        if literal and detail and judgment.intent not in ("off_topic", "clarification_request"):
            # Whatever the reply says, this detail is not asked a second time.
            stated = "stated"
            if detail["kind"] == "harm_prevention":
                # "Nein, es ging nur um die Behandlung" is a no, although it says more than that.
                # A yes with further words ("Ja, vielleicht") stays undecided; only a bare yes counts.
                stated = "nein" if explicit_yes_no(re.split(r"[,.;:]", reply.strip())[0]) == "nein" else "stated"
                if guide.item_details.get(detail["kind"]) == "ja" and not _PLAIN_YES.fullmatch(reply.strip()):
                    guide.item_details[detail["kind"]] = "stated"  # "Ja, schon."
            answered = judgment.intent == "answer" and judgment.sufficiency == "sufficient"
            guide.item_details.setdefault(detail["kind"], stated if answered else "open")
            if judgment.intent != "answer" or judgment.sufficiency != "sufficient":
                judgment = JudgmentResult(
                    intent="answer", sufficiency="sufficient", reasoning=judgment.reasoning,
                    evidence_quote=judgment.evidence_quote, acknowledgement=judgment.acknowledgement,
                    source_turn_number=len(turns),
                    validation_notes=[*judgment.validation_notes, f"Detail {detail['kind']} stays open."],
                )
        if literal and judgment.intent == "answer":
            if not detail and judgment.screen_answer and item["closed_question"]:
                guide.item_answer = judgment.screen_answer
            reported = guide.item_answer == "ja" or (
                guide.item_answer is None and bool(re.match(r"\s*ja\b", turns[0]["answer"], re.IGNORECASE))
            )
            details = open_details(
                item, turns, no_answer=guide.turns_without_answer, about=guide.detail_turns) if reported else []
            if details:
                next_detail = details[0]
                relevance_reason = "missing_detail"
                judgment = judgment.model_copy(update={
                    "sufficiency": "ambiguous",
                    "missing_information": [entry["question"] for entry in details],
                    "validation_notes": [*judgment.validation_notes, f"Detail {next_detail['kind']} not stated."],
                })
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
    if (
        literal
        and decision.action == "skip"
        and decision.skip_reason not in ("refused", "cannot_answer")
    ):
        decision = NavigationDecision(
            action="clarify",
            question_mode={"off_topic": "redirect", "unclear": "clarify"}.get(
                judgment.intent, "clarify",
            ),
            reason="The item stays open until it is answered or the participant asks to skip.",
        )

    if literal and judgment is not None and judgment.intent != "off_topic":
        guide.off_topic_replies = 0  # MAGI-32: only consecutive off-topic replies count.

    if literal and judgment is not None and decision.action == "clarify" and relevance_reason not in (
        "missing_detail", "bare_reply_to_model_question",  # the printed question follows; its answer counts
    ):
        # V17: count what stayed unresolved, so the same question cannot come back for ever.
        guide.unresolved_replies += 1
        guide.off_topic_replies += judgment.intent == "off_topic"
        if guide.off_topic_replies >= MAX_OFF_TOPIC_REPLIES or guide.unresolved_replies >= MAX_UNRESOLVED_REPLIES:
            decision = NavigationDecision(
                action="skip", skip_reason="unresolved",
                reason="Follow-ups used up. The item is recorded as unresolved, never as a denial.",
            )

    if literal and judgment is not None and decision.action == "rephrase":
        # V18 (MAGI-32): real requests for an explanation have no limit and never skip the item.
        # If only the model believes that an answer is one, it counts as an unresolved reply;
        # otherwise a misjudged answer could bring back the same question for ever.
        if not asks_for_explanation(answer_text):
            guide.unresolved_replies += 1
            if guide.unresolved_replies >= MAX_UNRESOLVED_REPLIES:
                decision = NavigationDecision(action="skip", skip_reason="unresolved",
                                              reason="Follow-ups used up. The item is recorded as unresolved, never as a denial.")
    if literal and item["safety_relevant"] and decision.action == "skip" and guide.safety_pause_message:
        if decision.skip_reason != "refused":
            return _safety_pause(guide, recorder, item, judgment, "The safety item stayed unresolved.")
        # Declining stays possible without a penalty, but the study team must be able to see it.
        recorder.log_system_event(item["id"], "safety_item_declined", "The participant declined the safety item.")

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
            if judgment is not None and judgment.intent == "cannot_answer":
                text = " ".join((
                    guide.messages["gentle_intro"],
                    guide.messages["clarify_offer"],
                ))
                trace["question_source"] = "guide_gentle"
            elif relevance_reason == "missing_detail":
                text = next_detail["question"]
                trace["question_source"] = "guide_detail"
                redirect_feedback = _acknowledgement(acknowledge, guide, answer_text, judgment)
                if guide.is_stock_acknowledgement(redirect_feedback):
                    # "Gehen wir einen Schritt weiter" would be wrong: the topic stays the same.
                    redirect_feedback = guide.messages.get("detail_intro", "")
            elif relevance_reason == "partial_safety_denial":
                text = _safety_remainder(item, answer_text)
                trace["question_source"] = "guide_detail"
                redirect_feedback = guide.messages.get("detail_intro", "")
            elif relevance_reason == "bare_reply_to_model_question":
                text = guide.presentation_text(item)
                trace["question_source"] = "guide"
                redirect_feedback = guide.messages.get("printed_question_intro", "")
            elif relevance_reason == "unclear_low_mood_duration":
                text = "Hielt die gedrückte Stimmung mindestens zwei Wochen lang fast jeden Tag an?"
                trace["question_source"] = "guide_clarification"
            else:
                text = _literal_followup(
                    llm, guide, item, decision, judgment, trace, language, relevance_reason,
                )
                if (item["binary_screen"] and trace.get("question_source") == "guide_clarification"
                        and judgment is not None and judgment.intent == "answer"):
                    redirect_feedback = _acknowledgement(acknowledge, guide, answer_text, judgment)
            if text is None and guide.messages.get("printed_question_intro"):
                # Without a usable new wording the printed question is better than an apology.
                recorder.log_system_event(item["id"], "question_agent_fallback", "Printed question repeated.")
                text = guide.pending_detail["question"] if guide.pending_detail else guide.presentation_text(item)
                trace["question_source"] = "guide"
                redirect_feedback = guide.messages["printed_question_intro"]
                if (decision.action == "rephrase" and not guide.pending_detail and item["clarification_text"]
                        and guide.item_turns[-1]["prompt"] == text):
                    # The printed question was just not understood: the approved explanation again.
                    text, redirect_feedback = item["clarification_text"], guide.messages["rephrase_intro"]
                    trace["question_source"] = "guide_clarification"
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
            acknowledgement = social_acknowledgement(llm, guide, item, judgment, language)
            redirect_feedback = f"{acknowledgement} {guide.next_message('redirect_first')}"
            trace["redirect_count"] = guide.current_interaction_count("redirect") + 1

        # V17 (MAGI-76): after "Nein, so lange nicht, aber ich bin sehr allein" the model liked to
        # ask about the loneliness. Acknowledge the burden, then stay with the open question.
        burden_clarification = (
            literal and item["binary_screen"] and decision.question_mode == "clarify"
            and judgment is not None and judgment.intent == "answer" and names_burden(answer_text)
            and trace.get("question_source") in (None, "question_agent")
            and item["clarification_text"] and item["clarification_text"] not in [t["prompt"] for t in guide.item_turns]
        )
        if burden_clarification:
            text = item["clarification_text"]
            trace["question_source"] = "guide_clarification"
            redirect_feedback = guide.next_acknowledgement("", _EMPATHIC_REPLIES)

        if text is None:
            # Deterministic fallback when the Question Agent fails twice.
            recorder.log_system_event(
                item["id"],
                "question_agent_fallback",
                "invalid or failed output",
            )
            #EMSAG: RT02: "anders gefragt:" ist not used anymore
            if decision.question_mode == "rephrase":
                if guide.language == "de":
                    fallback_candidates = [
                        "Ich meine, ob Sie die Frage in Ihren eigenen Worten beschreiben können. Was bedeutet sie für Sie?",
                        "Welcher Teil der Frage ist für Sie unklar?",
                        "Gibt es ein bestimmtes Wort in der Frage, das ich erklären soll?",
                    ]
                else:
                    fallback_candidates = [
                        "I mean, could you describe the question in your own words? What does it mean to you?",
                        "Which part of the question is unclear to you?",
                        "Is there a particular word in the question that I should explain?",
                    ]

                previous_prompts = {
                    " ".join((turn.get("prompt") or "").casefold().split())
                    for turn in guide.item_turns
                }

                text = next(
                    (
                        candidate
                        for candidate in fallback_candidates
                        if " ".join(candidate.casefold().split()) not in previous_prompts
                    ),
                    guide.messages.get("rephrase_unavailable", fallback_candidates[-1]),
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
        if (
            literal
            and item["binary_screen"]
            and decision.question_mode != "gentle"
            and trace.get("question_source") != "guide_probe"
        ):
            kind = "rephrase"
        elif guide.source_bound_followups and judgment is not None and judgment.intent == "unclear":
            kind = "unclear"
        if not guide.start_clarification(text, kind=kind):
            return _technical_failure(
                guide, recorder, item, "Failed to start clarification.", event_type="clarification_state_update_failed",
            )
        guide.consecutive_system_errors = 0
        guide.free_question_pending = trace.get("question_source") == "question_agent"
        if next_detail is not None and trace.get("question_source") == "guide_detail":
            guide.pending_detail = next_detail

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

    closed = {}
    if literal and decision.action == "advance":
        if guide.item_answer:
            closed["item_answer"] = guide.item_answer
        if item["required_details"] and guide.item_answer != "nein":
            closed["item_details"] = {entry["kind"]: guide.item_details.get(
                entry["kind"], "stated" if detail_stated(
                    entry, guide.item_turns, details=item["required_details"], item_id=item["id"], no_answer=guide.turns_without_answer, about=guide.detail_turns,
                ) else "not_asked",
            ) for entry in item["required_details"]}
    clarifications_used = guide.current_clarification_count()
    record_start = len(guide.records)
    if decision.action == "advance":
        record = build_item_record(item, list(guide.item_turns), "answered", judgment=judgment,
                                   decision=decision, clarifications_used=clarifications_used)
        record.update(closed)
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
            acknowledgement = social_acknowledgement(llm, guide, item, judgment, language)
            feedback = f"{acknowledgement} {guide.next_message('skip_off_topic')}"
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


def end_interview_early(guide, recorder) -> None:
    """The participant stops (typed or by button). The status is not "completed" (MAGI-38)."""
    item = guide.current_question()
    if item is not None:
        record = None
        if guide.item_turns:
            record = build_item_record(item, list(guide.item_turns), "skipped", skip_reason="ended_early",
                                       clarifications_used=guide.current_clarification_count())
        guide.end_early(record)
        recorder.log_system_event(item["id"], "ended_early", "The participant ended the interview.")
    recorder.save()


def save_safety_pause(recorder) -> None:
    """The help notice comes before the record: without the database it is shown anyway.

    The answer stays in memory and is written with the next successful save.
    """
    try:
        recorder.save()
    except Exception as exc:
        print(f"[safety] The pause could not be saved: {type(exc).__name__}")


def _safety_pause(guide, recorder, item, judgment, reason: str) -> TurnOutcome:
    """Stop at a safety item and keep the answer, the judgment and the reason in the record."""
    recorder.record_judgment(item["id"], judgment)
    guide.paused = guide.safety_paused = True
    recorder.log_system_event(item["id"], "safety_pause", reason)
    save_safety_pause(recorder)
    return TurnOutcome(guide.safety_pause_message, None, None, {"action": "safety_pause"})


# An off-topic reply must not judge, reassure, advise or name medicines.
_UNSUITABLE_SMALL_TALK = re.compile(
    r"\b(?:diagnos\w*|störung\w*|symptom\w*|mani(?:e|sch\w*)|depressi\w*|bipolar\w*|sollten|müssen|unbedenklich|"
    r"beweist|google|ratsam|rat(?:e|en)|trinken|einnehm\w*|interessante beobachtung|nehmen sie|harmlos|normal|gefährlich|keine sorge|hilf\w*|helfen|wirk(?:t|en)|"
    r"heil(?:t|en)|\w*störung\w*|\w*schmerz\w*|krank\w*|therap\w*|behandl\w*|panik\w*|psych\w*)\b|"
    r"\bgut (?:zu hören|zu wissen)\b|\bschön zu hören\b|"
    # Instructions ("Spritzen Sie mehr ...", "Sie können ... nehmen") whatever they are about.
    r"(?:^|[.!:;]\s+)(?:(?:bitte|dann|am besten)\s+)?(?!(?:haben|hatten|sind|waren|klingen)\b)\w+e?n sie\b|"
    r"\bsie (?:können|könnten|dürfen|brauchen|sollen)\b|\bversuchen\b|\bam besten\b|\bempfehl\w*", re.IGNORECASE,
)


# Whether a person or a program is asking must be answered honestly with every language model.
_ABOUT_THE_BOT = re.compile(
    r"(?:(?:und|sag mal|entschuldigung|moment)[, ]+)?(?:wer|was) (?:bist du|sind sie)(?: (?:eigentlich|denn|überhaupt))*[?!. ]*|"
    r"(?:(?:und|sag mal|entschuldigung|moment)[, ]+)?(?:bist du|sind sie|spreche ich(?: hier)? mit|rede ich(?: hier)? mit|schreibe ich(?: hier)? mit) "
    r"(?:(?:eigentlich|denn|überhaupt|wirklich|echt) )*(?:ein(?:e[mnr]?)? )?(?:echte[rnm]? |richtige[rnm]? )?"
    r"(?:mensch(?:en)?|person|roboter|computer|programm|maschine|bot|chatbot|ki|künstliche intelligenz)\b[^.!?]{0,40}[?!. ]*", re.IGNORECASE)

# Health topics get a fixed reply: no word list can check every medical statement of a model.
_HEALTH_TOPIC = re.compile(
    r"\w*schmerz\w*|\bkrank\w*|\bkrebs|\w*störung\w*|\b(?:fieber|übel|übelkeit|schwindel\w*|arzt|ärztin|ärzte|doktor|klinik|"
    r"krankenhaus|therap\w*|psych\w*|diagnos\w*|symptom\w*|medikament\w*|medizin\w*|tablette\w*|pille\w*|tropfen|dosis|"
    r"antidepress\w*|depress\w*|manisch\w*|manie|bipolar\w*|panik\w*|angst|ängste|drogen?|alkohol|schwanger\w*|allergi\w*|"
    r"durchfall|verstopfung|erbrech\w*|magen\w*|bauch\w*|rücken\w*|zahn\w*|haut\w*|juck\w*|gesundheit\w*|blutdruck|blutzucker|diabet\w*|insulin|asthma\w*|epilep\w*|herz(?!lich)\w*|infarkt|schlaganfall|migräne|tumor\w*|grippe|corona|covid\w*|"
    r"husten|erkält\w*|impf\w*|operation\w*|operiert|spritze\w*|rezept\w*|nebenwirkung\w*|cortison\w*|unfall|verletz\w*|blut\w*|"
    r"infekt\w*|entzünd\w*|ibuprofen|paracetamol|aspirin|diclofenac|lithium)\b", re.IGNORECASE,
)


# Harmless nouns a reply may add; every other noun has to come from the participant.
_SMALL_TALK_NOUNS = frozenset(
    "tag tage tagen abend morgen wochenende moment zeit freude spaß idee situation erlebnis gefühl ärger stress lärm ruhe pause "
    "geduld gespräch interview frage computerprogramm programm mensch computer chatbot studie stimmung abwechslung erinnerung "
    "herausforderung überraschung glück pech geschichte thema alltag leben dank "
    "begleiter gesellschaft tier tiere hund hunde katze freund freunde familie nachbar humor spiel essen genuss wetter sonne "
    "regen musik film buch sport urlaub reise arbeit verkehr auto".split()
)


# Every sentence starts with a capital, so the first word must be one of these or come from the participant.
_SENTENCE_OPENERS = frozenset(
    "das dass dies ich es dann da so wie ja nein oh ach okay ein eine der die den dem manchmal solche so was wenn auch schön gut "
    "klar verständlich natürlich danke vielen leider in im an am bei mit und aber hier heute gerade sie ihr ihre ihren verstanden".split()
)


def _ungrounded_nouns(reply: str, message: str) -> list[str]:
    """Nouns the participant did not use, e.g. a medicine. German nouns are capitalised."""
    said = re.findall(r"\w{4,}", message.casefold())
    found = []
    for sentence in re.split(r"(?<=[.!:])\s+", reply):
        for position, word in enumerate(re.findall(r"\w+", sentence)):
            if position == 0 and word.casefold() in _SENTENCE_OPENERS:
                continue
            if word[0].isupper() and word.casefold() not in {"sie", "ihr", "ihre", "ihren", "ihrem", "ihrer", "ihres", "ihnen"} | _SMALL_TALK_NOUNS:
                low = word.casefold()
                if low not in message.casefold() and not any(low.startswith(stem[:max(4, len(stem) - 2)]) for stem in said):
                    found.append(word)
    return found


def social_acknowledgement(llm, guide, item, judgment=None, language="German") -> str:
    """React to what the participant actually said before returning to the interview.

    V17 (MAGI-76): the structured guide used one fixed sentence for nearly every remark.
    The Question Agent now writes the reply; its text is filtered, and without a usable
    one the sentence of the Judgment Agent or a fixed sentence is used. The interview
    question itself never comes from the model.
    """
    if guide.literal_delivery:
        if item["safety_relevant"]:
            return guide.messages["acknowledge"]
        if _ABOUT_THE_BOT.fullmatch(guide.item_turns[-1]["answer"].strip()) and guide.messages.get("about_bot"):
            return guide.messages["about_bot"]
        if _HEALTH_TOPIC.search(guide.item_turns[-1]["answer"]):
            return guide.messages.get("health_topic", guide.messages["acknowledge"])
    generated = generate_redirect_acknowledgement(llm, item, guide.item_turns, language=language)
    if not guide.literal_delivery:
        return generated or guide.messages.get("redirect_acknowledge", guide.messages["acknowledge"])

    judged = judgment.acknowledgement if judgment and judgment.evidence_quote else ""
    for candidate in (generated, judged):
        candidate = " ".join((candidate or "").split())
        if (candidate and len(candidate) <= 250 and not any(char in candidate for char in "?[]{}<>")
                and not _UNSUITABLE_SMALL_TALK.search(candidate) and not _HEALTH_TOPIC.search(candidate)
                and not _ungrounded_nouns(candidate, guide.item_turns[-1]["answer"])):
            return candidate
    return guide.next_message("redirect_acknowledge")


def _fixed_screen_followup(guide, item, answers, heard) -> str | None:
    """A prepared follow-up for a screening item that keeps the meaning of yes and no."""
    options = [item["clarification_text"], *item["clarification_alternatives"]]
    if item.get("explicit_current_timeframe") and guide.language == "de":
        options += [f"{item.get('intro') or ''} Traf das im letzten Monat auf Sie zu?".strip(),
                    "War das bei Ihnen im letzten Monat der Fall?"]
    for option in options:
        valid = validate_question(option, item["text"], answers, heard) if option else None
        if valid:
            return valid
    return None


def _literal_followup(llm, guide, item, decision, judgment, trace, language, relevance_reason) -> str | None:
    """Explain or clarify the current DIAMOND item without replaying it."""
    turns = guide.item_turns
    heard = [guide.presentation_text(item), *(turn["prompt"] for turn in turns)]
    answers = [turn["answer"] for turn in turns]
    mode = decision.question_mode or "clarify"

    # For an off-topic answer, return to the exact active guide question.
    # Do not ask the model to invent a redirect question.
    if judgment is not None and judgment.intent == "off_topic":
        trace["question_source"] = "guide"
        return guide.pending_detail["question"] if guide.pending_detail else guide.presentation_text(item)

    # Use only project-approved wording when the participant asks for an
    # explanation. Cycle through the approved alternatives before repeating.
    if mode == "rephrase" and guide.pending_detail:
        # The question back concerns the follow-up detail, not the whole item.
        explained = guide.messages.get(f"explain_{guide.pending_detail['kind']}")
        if explained and turns[-1]["prompt"] != explained:
            trace["question_source"] = "guide_clarification"
            return explained
        # Just explained: the detail itself again, then in turns. The explanation of the whole question
        # would let "Ja" to the symptom be stored as the detail.
        trace["question_source"] = "guide"
        return guide.pending_detail["question"]
    if mode == "rephrase":
        approved_options = [
            item.get("clarification_text"),
            *item.get("clarification_alternatives", []),
        ]
        for approved_text in approved_options:
            if approved_text and approved_text not in heard:
                trace["question_source"] = "guide_clarification"
                return approved_text

        # All approved phrasings were already shown.
        # Continue to the Question Agent below for a new validated rephrasing.
        pass
    index = judgment.probe_index if judgment and mode == "clarify" else None
    if index and 1 <= index <= len(item["probes"]):
        probe = validate_question(item["probes"][index - 1], item["text"], answers, heard)
        if probe:
            trace.update(question_source="guide_probe", probe_index=index)
            return probe

    # V17: a "nein" decides a screening item, so the follow-up has to ask the same thing. The
    # model once asked "Gab es eine Veränderung ...?", and "Nein, mir macht gar nichts mehr
    # Freude" closed the item as a denial. Fixed wording comes first; the model is the reserve.
    if mode == "clarify" and item["binary_screen"] and not relevance_reason:
        fixed = _fixed_screen_followup(guide, item, answers, heard)
        if fixed:
            trace["question_source"] = "guide_clarification"
            return fixed

    text = generate_clarification_question(
        llm, item, turns, judgment.missing_information if judgment else [],
        mode=mode, language=language,
    )
    # Keep date clarifications focused on episode boundaries.
    if text and relevance_reason == "missing_episode_bounds":
        question = re.split(r"(?<=[.!:])\s+", text)[-1]
        if not re.search(
            r"\b(?:wann|beginn|begonnen|angefangen|ende|geendet|"
            r"andauert|andauern|noch an|noch läuft|läuft noch)\b",
            question, re.IGNORECASE,
        ):
            text = None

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

    if mode != "clarify" or item.get("safety_relevant") or relevance_reason:
        return None

    if (
        item["binary_screen"]
        and item.get("explicit_current_timeframe")
        and guide.language == "de"
    ):
        intro = item.get("intro") or ""

        for prompt in (
            f"{intro} Traf das im letzten Monat auf Sie zu?".strip(),
            "War das bei Ihnen im letzten Monat der Fall?",
        ):
            fallback = validate_question(prompt, item["text"], answers, heard)

            if fallback:
                trace["question_source"] = "guide_clarification"
                return fallback

        return None

    key = "clarify_binary" if item["binary_screen"] else "clarify_detail"
    fallback = guide.messages.get(key)

    if fallback and fallback not in heard:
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

# "Mein Mann hat mich verlassen", but not "Auf meine Familie kann ich mich verlassen".
_LEFT = (r"(?:(?:hat|haben|hatte|hatten) (?:\w+ ){0,3}mich (?:(?!auf (?!einmal))\w+ ){0,5}verlassen|"
         r"mich (?:(?!auf (?!einmal))\w+ ){0,5}verlassen (?:hat|haben|hatte|hatten)|wurde (?:\w+ ){0,4}verlassen|verlassen worden)")
# "Meine Arbeit verloren", but not "bei der Arbeit den Faden verloren".
_LOST = (r"(?:job|arbeit\w*|stelle|wohnung|haus|partner\w*|freund\w*|mann|ehemann|frau|ehefrau|kind\w*|baby|sohn|tochter|bruder|schwester|"
         r"eltern|mutter|vater|oma|opa)\s+(?:(?!(?:den|die|das|an|kein\w*|interesse|lust|geduld|kilo|gewicht|motivation|konzentration)\b)\w+ ){0,3}verloren")
# V17 (MAGI-76): empathy needs a burden in the participant's own words. Without one,
# the bot stays neutral instead of interpreting ("Das klingt nach einer belastenden Zeit").
_BURDEN = re.compile(
    r"\b(?:belast\w*|traurig\w*|niedergeschlagen\w*|deprimiert\w*|verzweif\w*|hoffnungslos\w*|wertlos\w*|"
    r"einsam\w*|allein gelassen|(?:mich|sehr|so|richtig|ganz|völlig|total) allein|(?:war|ist|wurde|wird) (?:(?:mir|alles|es|das) ){0,2}zu viel|angst|ängste|panik|geweint|weinen|weine|schuldig\w*|meine schuld|schuld (?:daran|an allem)|an allem schuld|schäme\w*|geschämt|"
    r"überfordert\w*|erschöpf\w*|tod|gestorben|verstorben|todesfall|trauer\w*|trennung|verlassen worden|"
    r"gekündigt|scheidung|gelitten|leide|mobbing|gemobbt|misshandelt|missbraucht|vergewaltigt|schulden\w*|"
    r"am boden|im stich gelassen|macht mich (?:\w+ )?(?:kaputt|fertig|krank)|"
    r"verunglückt|fehlgeburt|totgeburt|" + _LEFT + r"|freunde (?:waren|sind) (?:\w+ )?weg|"
    + _LOST + r"|"
    r"schlimm\w*|furchtbar\w*|schrecklich\w*|unerträglich\w*|quäl\w*|"
    r"nicht (?:gut|leicht|mehr (?:weiter|können|konnte|ausgehalten))|schwer (?:für mich|gefallen|auszuhalten)|"
    r"(?:sehr|so|echt|wirklich|ganz) schwer)\b", re.IGNORECASE,
)
_BURDEN_DENIED = re.compile(r"\b(?:nicht|nie|niemals|kein\w*|weder|ohne|kaum)\b", re.IGNORECASE)
# V18: losing someone or something needs other words than "Das klingt belastend."
_LOSS = re.compile(
    r"\b(?:gestorben|verstorben|todesfall|verunglückt|fehlgeburt|totgeburt|trennung|scheidung|gekündigt|" + _LOST + r"|" + _LEFT + r")\b",
    re.IGNORECASE)
_GENERIC_THANKS = re.compile(r"\W*(?:(?:vielen |herzlichen )?dank|danke|verstanden|okay|ok|gut|alles klar|in ordnung|ich verstehe)"
                             r"(?: für (?:ihre|die) (?:\w+ )?(?:antwort|angabe|auskunft|information|rückmeldung))?\W*", re.IGNORECASE)
_LOSS_REPLIES = ("Das tut mir leid.", "Das ist ein schwerer Einschnitt.")
# V18: everyday strain gets a small sign of attention, no strong words.
_STRAIN = re.compile(
    r"\b(?:unangenehm\w*|nervt\w*|genervt|anstrengend\w*|gerädert|müde|gestresst|stress\w*|streit\w*|kaputt|fällt mir (?:\w+ ){0,3}schwer\w*|"
    r"zurückgezogen|nur noch im bett|kaum (?:\w+ ){0,3}(?:freude|aus dem bett|aufstehen|konzentrieren)|nichts (?:mehr )?(?:\w+ )?freude|"
    r"nicht (?:ein)?mal (?:\w+ ){1,6}freude)\b",
    re.IGNORECASE)
# Little sleep is no strain in a high phase: "Ich habe kaum geschlafen und wollte drei Firmen gründen."
_SLEEPLESS = re.compile(r"\b(?:(?:stundenlang|nächtelang|nachts|die ganze nacht) wach|kaum (?:\w+ ){0,3}(?:geschlafen|schlafen))\b", re.IGNORECASE)
_STRAIN_REPLIES = ("Das klingt anstrengend.", "Danke, dass Sie das so genau beschreiben.", "Das ist sicher nicht angenehm.")
_EMPATHIC_REPLIES = (
    "Das klingt belastend.",
    "Danke, dass Sie das so offen erzählen.",
    "Das ist viel, was Sie da beschreiben.",
)


def names_burden(text: str, words: re.Pattern = _BURDEN) -> bool:
    """True when the participant states a burden, and does not just deny one."""
    for clause in re.split(r"[.,;!?]|\baber\b|\bund\b", text or ""):
        found = words.search(clause)
        if found and re.search(r"\bniemand(?:en)? (?:\w+ ){0,2}$", clause[:found.start()], re.IGNORECASE):
            continue  # "Niemand ist gestorben." names no loss, "einsam, weil niemand da war" does.
        if found and (found.group().casefold().startswith(("nicht ", "kaum ", "nichts ")) or not _BURDEN_DENIED.search(clause)):
            return True
    return False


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

        candidate = " ".join(judgment.acknowledgement.split()) if (
            judgment
            and judgment.intent == "answer"
            and judgment.evidence_quote
            and judgment.acknowledgement
        ) else ""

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

        if getattr(guide, "literal_delivery", False) is True and guide.language == "de":
            if not names_burden(answer_text):
                low_phase = str((guide.current_question() or {}).get("id", "")).startswith("D_")
                if names_burden(answer_text, _STRAIN) or low_phase and names_burden(answer_text, _SLEEPLESS):
                    return guide.next_acknowledgement("", _STRAIN_REPLIES)
                # The word list cannot know every burden: a short "Das klingt belastend" from the
                # model stays, a reading of the situation or any comment on a denial does not.
                reading = re.match(r"(?:das|es) klingt(?:,? (?:nach|als|so|wie)\b)", candidate, re.IGNORECASE)
                denial = re.match(r"\W*(?:nein|nee|nö)\b", answer_text, re.IGNORECASE)
                return guide.next_acknowledgement("" if reading or denial else candidate)
            loss = names_burden(answer_text, _LOSS)
            if _GENERIC_THANKS.fullmatch(candidate):
                candidate = ""
            return guide.next_acknowledgement(candidate, _LOSS_REPLIES + _EMPATHIC_REPLIES if loss else _EMPATHIC_REPLIES)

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
        recorder.log_system_event(item["id"], "technical_pause", "Repeated technical failures.")
        recorder.save()
        return TurnOutcome(guide.messages["paused"], None, None, {"action": "paused", "detail": detail})
    recorder.save()
    repeat = None if guide.source_bound_followups else guide.active_prompt_text()
    return TurnOutcome(guide.messages["system_error"], repeat, "question" if repeat else None,
                       {"action": "system_error", "detail": detail})
