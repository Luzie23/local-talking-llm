"""
INTERVIEW GUIDE
=================
Reads one interview guide file from study_content/interviews/*.yaml and
keeps the explicit INTERVIEW STATE for the current participant: which item
is active, what the participant has said about it so far, how much of the
clarification budget is used, and the finished per-item records.

This file deliberately knows nothing about the LLM, audio, or the web
server. It is the state store that the Orchestrator
(backend/agents/interview_orchestrator.py) reads and changes. The
Navigation Agent only PROPOSES actions; the Orchestrator validates them and
then calls the state-changing methods here (begin_clarification(),
finish_item(), ...). Nothing in this file decides what an answer means.

Per the project's core principle "the LLM presents, it does not invent":
question wording always comes from the YAML file. The Question Agent may
explain or reformulate the CURRENT item, but never adds new items.

Items may define a source page, a presentation intro, a clarification
budget and an explicit successor. A non-interactive item records a
clinician's review step or checks a negative-answer gate.

Guide-level fields added for the agent workflow:
  default_max_clarifications  project rule, default 1
  skip_phrases                exact explicit skip commands (deterministic,
                              works even if the LLM fails)
  interaction_messages        fixed texts for skips/technical problems

Used by: backend/app.py, backend/agents/interview_orchestrator.py.
"""
import os
import json
from pathlib import Path
import copy
import re
from collections import Counter
from dataclasses import asdict

import yaml

from agents.answer_evidence import DETAIL_KINDS
from backend.agents.diagnosis_agent import (
    BranchAdvisor, BranchContext, BranchProposal, DiagnosisAgent, ScreenCheck,
)

INTERVIEWS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "study_content", "interviews"
)

# Value used by next_step to mark the end of the interview.
END_MARKER = "END"

_CURRENT_TIMEFRAME = re.compile(r"\b(?:im letzten Monat|aktuelle Episode)\b", re.IGNORECASE)

_GERMAN_MONTH = r"(?:Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember)"
_GERMAN_DATE = rf"(?:[1-9]|[12]\d|3[01])\.\s+{_GERMAN_MONTH}(?:\s+\d{{4}})?"
_EPISODE_DATE_RANGE = re.compile(
    rf"(?:^|(?<=[.!?])\s+)((?:Diese|Die) (?:Phase|Periode|Episode) (?:dauerte|ging) vom "
    rf"{_GERMAN_DATE} bis (?:zum )?{_GERMAN_DATE})(?=\.|\s*$)", re.IGNORECASE,
)

# Fallback fixed texts. A guide can
# override any of them under "interaction_messages". They are deliberately
# fixed rather than LLM-generated so that a refusal can never be answered
# with persuasion, and so that they still work when the model fails.
DEFAULT_MESSAGES = {
    "de": {
        "skip_refused": "Das ist völlig in Ordnung, wir lassen diese Frage aus.",
        "skip_unresolved": "Danke. Wir gehen zur nächsten Frage weiter.",
        "skip_cannot_answer": "Das ist in Ordnung. Wir gehen zur nächsten Frage weiter.",
        "system_error": "Entschuldigung, bei der Verarbeitung gab es ein technisches Problem. "
                        "Könnten Sie Ihre Antwort bitte noch einmal senden?",
        "paused": "Es gibt gerade ein anhaltendes technisches Problem. Das Interview ist pausiert. "
                  "Bitte wenden Sie sich an das Studienteam. Ihre bisherigen Antworten bleiben erhalten. "
                  "Sobald das Problem behoben ist, senden Sie Ihre letzte Antwort hier einfach noch einmal.",
        "acknowledge": "Danke für Ihre Antwort.",
        "rephrase_unavailable": "Ich konnte die Frage gerade nicht verständlich umformulieren.",
    },
    "en": {
        "skip_refused": "That is completely fine, we will leave this question out.",
        "skip_unresolved": "Thank you. Let's move on to the next question.",
        "skip_cannot_answer": "That's fine. Let's move on to the next question.",
        "system_error": "Sorry, there was a technical problem processing your answer. "
                        "Could you please send it again?",
        "paused": "There is an ongoing technical problem. The interview is paused. "
                  "Please contact the study team. Your previous answers are kept. "
                  "Once the problem is solved, simply send your last answer here again.",
        "acknowledge": "Thank you for your answer.",
        "rephrase_unavailable": "I couldn't make the question clearer just now.",
    },
}

DEFAULT_SKIP_PHRASES = {
    "de": [
        "überspringen",
        "frage überspringen",
        "die frage überspringen",
        "diese frage überspringen",
        "das überspringen",
        "überspringe diese frage",
        "nächste frage",
        "weiter",
        "keine angabe",
        "diese frage nicht beantworten",
        "die frage nicht beantworten",
        "das nicht beantworten",
        "darauf nicht antworten",
        "darüber nicht sprechen",
        "diese frage möchte ich nicht beantworten",
        "diese frage will ich nicht beantworten",
        "darauf möchte ich nicht antworten",
        "darauf will ich nicht antworten",
        "das möchte ich nicht beantworten",
        "darüber möchte ich nicht sprechen",
    ],
    "en": ["skip", "skip this", "skip this question", "next question", "pass"],
}


_EXPLICIT_YES = re.compile(
    r"ja(?:[,.! ]+(?:genau|natürlich|klar|absolut|eindeutig|auf jeden fall|ganz sicher|das stimmt|"
    r"das trifft zu|das war so|so war das|schon))?|"
    r"auf jeden fall|ganz sicher|das stimmt|das trifft zu",
)
_EXPLICIT_NO = re.compile(
    r"nein(?:[,.! ]+(?:(?:überhaupt|gar|absolut|wirklich|definitiv|bestimmt|eindeutig) nicht|"
    r"auf keinen fall|noch nie|nie|das stimmt nicht|das trifft nicht zu|das war nicht so|"
    r"das war (?:bei mir |auch )*(?:gar |noch )?(?:nicht|nie) so|(?:das )?(?:war|ist|gab es) bei mir (?:auch |gar )?nicht(?: so| der fall)?|"
    r"bei mir (?:auch |gar )?nicht|(?:das|so ?was|so etwas|so eine (?:zeit|phase)) (?:kenne|kannte|hatte) ich (?:auch |gar )*(?:nicht|nie)|"
    r"das hatte ich (?:gar )?nicht))?|"
    r"(?:überhaupt|gar|absolut|definitiv) nicht|auf keinen fall|noch nie|das trifft nicht zu",
)


# "Ach so. Nein, ..." after an explanation is an answer, not another question.
_LEAD_IN = re.compile(r"^(?:(?:ach so|achso|ach|ah|aha|okay|ok|verstehe|ich verstehe|alles klar|danke|hm+|also)[,.! …]+)+")


def without_lead_in(answer: str) -> str:
    """"Okay, nein." -> "nein." (lower case)"""
    return _LEAD_IN.sub("", " ".join(answer.casefold().split()))


def explicit_yes_no(answer: str) -> str | None:
    """Recognize standalone, unqualified German affirmations and denials."""
    normalized = " ".join(answer.casefold().strip().rstrip(".!").split())
    normalized = without_lead_in(normalized)
    if _EXPLICIT_YES.fullmatch(normalized):
        return "ja"
    if _EXPLICIT_NO.fullmatch(normalized):
        return "nein"
    return None


class GuideConfigError(ValueError):
    """Raised when a guide file is incomplete or inconsistent (e.g. an
    unfilled template item or a next_step pointing to a missing item)."""


class InterviewGuide:
    """Tracks one participant's progress through one interview guide file."""

    def __init__(self, guide_filename: str, *, shadow_branch_agent: BranchAdvisor | None = None):
        """
        Load a guide file, flatten its items into one ordered list and
        validate the configured transitions.

        Args:
            guide_filename: File name inside study_content/interviews/,
                e.g. "diamond_mood_de.yaml".
            shadow_branch_agent: Optional comparison adapter for prepared test runs.

        Raises:
            GuideConfigError: if an item has no question text or a next_step target does not exist.
        """
        path = os.path.join(INTERVIEWS_DIR, guide_filename)
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        self.guide_id = data.get("guide_id", guide_filename)
        self.title = data.get("title", "")
        self.behavior_profile = data.get("behavior_profile")

        #emsag 18.10.2026 extra changes:
        # Optional metadata for future interview-guide formats.
        # Defaults preserve compatibility with existing YAML files.
        self.guide_version = data.get("guide_version", "1.0")
        self._diagnosis_agent = DiagnosisAgent()
        self._shadow_branch_agent = shadow_branch_agent
        self.clinical_reviewer = None
        self.language = data.get("language", "de")
        self.interview_type = data.get("interview_type", "structured")
        self.navigation_mode = data.get("navigation_mode", "sequential")
        self.evidence_screening = self.navigation_mode == "evidence_screening"
        self.evidence_scope = data.get("evidence_scope", "guide")
        self.literal_delivery = data.get("literal_delivery") is True
        self.source_bound_followups = bool(data.get("source_bound_followups", False))
        #emsag 18.10.2026 extra changes:

        if self.guide_id == "diamond_mood_de" and self.guide_version.startswith(("1.5.02-v13.", "1.5.02-v17.", "1.5.02-v18.")):
            if not (self.literal_delivery and self.source_bound_followups and self.evidence_screening):
                raise GuideConfigError("DIAMOND requires literal wording, source-bound follow-ups and evidence screening.")

        self.content_source = data.get("content_source", "unspecified")

        self.framing_message = (data.get("framing_message") or "").strip()
        self.closing_message = (data.get("closing_message") or "").strip()

        self.safety_pause_message = (data.get("safety_pause_message") or "").strip()

        # Project rule: one clarification/reformulation
        # attempt per item unless the guide says otherwise.
        self.default_max_clarifications = max(0, int(data.get("default_max_clarifications", 1)))

        lang = self.language if self.language in DEFAULT_MESSAGES else "de"
        self.messages = dict(DEFAULT_MESSAGES[lang])
        self.messages.update(data.get("interaction_messages") or {})
        self._message_alternatives = data.get("message_alternatives") or {}
        self._message_index: dict[str, int] = {}
        alternatives = data.get("acknowledgement_alternatives") or []
        self._acknowledgements = [self.messages["acknowledge"]]
        self._acknowledgements.extend(alternatives)
        phrases = data.get("skip_phrases") or DEFAULT_SKIP_PHRASES.get(lang, [])
        self.skip_phrases = [str(p).strip().lower() for p in phrases if str(p).strip()]

        self.questions = []
        for section in data.get("sections", []):
            section_title = section.get("section_title")
            for question in section.get("questions", []):
                text = (question.get("text") or "").strip()
                ask = bool(question.get("ask", True))
                if ask and not text:
                    raise GuideConfigError(
                        f"Item {question.get('id')!r} in {guide_filename} has no question text. "
                        "Template items must be filled from the licensed source before use."
                    )
                self.questions.append({
                    "id": question["id"],
                    "text": text,
                    "section_title": section_title,
                    "episode_scope": section.get("episode_scope"),
                    "episode_label": (section.get("episode_label") or "").strip(),
                    "date_range_from": question.get("date_range_from"),
                    "compares_with_baseline": bool(question.get("compares_with_baseline", False)),
                    "explicit_current_timeframe": bool(_CURRENT_TIMEFRAME.search(text)),
                    "optional_followup_answered_by": question.get("optional_followup_answered_by"),
                    "direct_distress_degree": bool(question.get("direct_distress_degree", False)),
                    # Legacy single-follow-up switch (kept for compatibility;
                    # the agent workflow uses the clarification budget below).
                    "allow_followup": bool(question.get("allow_followup", False)),

                    "criterion_id": question.get("criterion_id", question["id"]),
                    # Clarification is allowed by default; the budget decides
                    # how often (max_clarifications: 0 disables it).
                    "allow_clarification": bool(question.get("allow_clarification", True)),
                    "max_clarifications": max(0, int(question.get(
                        "max_clarifications", self.default_max_clarifications))),
                    "next_step": question.get("next_step"),

                    "criterion": (question.get("criterion") or "").strip(),
                    "probes": [str(p).strip() for p in (question.get("probes") or []) if str(p).strip()],
                    "clarification_text": (question.get("clarification_text") or "").strip(),
                    "clarification_alternatives": question.get("clarification_alternatives", []),
                    "clarification_checks": [str(check) for check in question.get("clarification_checks", [])],
                    "literal_question": self.literal_delivery,

                    "criterion_code": question.get("criterion_code"),
                    # Source introduction sentence shown once before the item.
                    "intro": (question.get("intro") or "").strip(),
                    "ask": ask,
                    "not_asked_reason": question.get("not_asked_reason"),
                    "note": (question.get("note") or "").strip(),
                    "negative_answer_gate": question.get("negative_answer_gate"),
                    "answer_gate": question.get("answer_gate"),
                    # V17: last-month severity block, decided from the episode outcome.
                    "episode_gate": question.get("episode_gate"),
                    # V17: yes/no reading of symptom questions, used by the printed skip rules.
                    "closed_question": bool(question.get("closed_question", False)),
                    "yes_needs_description": bool(question.get("yes_needs_description", False)),
                    # V17: printed parts of a compound question asked once if the answer omits them.
                    "required_details": question.get("required_details") or [],
                    "binary_screen": bool(question.get("binary_screen", False)),
                    "evidence_screen": self.evidence_screening,
                    "unless_screen_no": question.get("unless_screen_no"),
                    "requires_screen_yes": question.get("requires_screen_yes"),
                    "screen_group": question.get("screen_group"),
                    "text_source": question.get("text_source"),
                    "intro_source": question.get("intro_source"),
                    "clarification_source": question.get("clarification_source"),
                    "source_page": question.get("source_page"),
                    # Item touches suicidality/self-harm: flagged in the record
                    # for the clinician (the keyword safety check runs anyway).
                    "safety_relevant": bool(question.get("safety_relevant", False)),
                })

        # Transitions are validated once at load time so that a typo in
        # next_step fails loudly here instead of silently ending or
        # misrouting an interview later.
        self._index_by_id = {q["id"]: i for i, q in enumerate(self.questions)}
        if len(self._index_by_id) != len(self.questions):
            raise GuideConfigError(f"Duplicate item ids in {guide_filename}.")
        def display_key(item: dict) -> str:
            intro = item["intro"] if not self.literal_delivery or item["intro_source"] == "pdf" else ""
            return " ".join(f"{intro} {item['text']}".split())

        repeated_texts = Counter(display_key(q) for q in self.questions if q["ask"])
        for i, q in enumerate(self.questions):
            q["repeat_in_other_items"] = repeated_texts[display_key(q)] > 1
            if q["direct_distress_degree"] and (q["binary_screen"] or q["safety_relevant"] or not q["ask"]):
                raise GuideConfigError(f"Invalid direct distress configuration for {q['id']!r}.")
            if source := q["date_range_from"]:
                preceding = self.questions[i - 1] if i else None
                if (
                    not q["ask"] or q["binary_screen"] or q["safety_relevant"]
                    or not q["episode_scope"] or not preceding or preceding["id"] != source
                    or preceding["episode_scope"] != q["episode_scope"]
                ):
                    raise GuideConfigError(f"Invalid date range source for {q['id']!r}.")
            if earlier := q["optional_followup_answered_by"]:
                if not (self.literal_delivery and self.evidence_screening and q["ask"] and q["binary_screen"]):
                    raise GuideConfigError(f"Invalid optional follow-up {q['id']!r}.")
                self._validate_screen_sources(q, [earlier])
                original = self.questions[self._index_by_id[earlier]]
                if (q["source_page"], q["text"]) != (original["source_page"], original["text"]):
                    raise GuideConfigError(f"Optional follow-up {q['id']!r} has a different source question.")
            if q["requires_screen_yes"] is not None:
                if not self.evidence_screening or not q["ask"] or q["unless_screen_no"] is not None:
                    raise GuideConfigError(f"Invalid confirmed-screen prerequisite for {q['id']!r}.")
                self._validate_screen_sources(q, [q["requires_screen_yes"]])
            if q["unless_screen_no"] is not None:
                if not self.evidence_screening or not (q["ask"] and q["binary_screen"]):
                    raise GuideConfigError(f"Invalid conditional screen {q['id']!r}.")
                self._validate_screen_sources(q, [q["unless_screen_no"]])
            if q["screen_group"] is not None:
                if not self.evidence_screening or q["ask"] or not q["binary_screen"]:
                    raise GuideConfigError(f"Invalid screen group {q['id']!r}.")
                self._validate_screen_sources(q, q["screen_group"])
            for detail in q["required_details"]:
                wording = detail.get("question") if isinstance(detail, dict) else None
                if (
                    not wording or detail.get("kind") not in DETAIL_KINDS or not q["closed_question"]
                    or q["safety_relevant"] or not (wording in q["text"] or wording in q["probes"])
                ):
                    raise GuideConfigError(f"Follow-up detail of {q['id']!r} must use the item's printed wording.")
            if (gate := q["episode_gate"]) is not None and (
                q["ask"] or gate.get("episode") not in ("M", "D")
                or self._index_by_id.get(gate.get("otherwise"), -1) <= i
            ):
                raise GuideConfigError(f"Invalid episode gate {q['id']!r}.")
            target = q["next_step"]
            if target not in (None, END_MARKER) and target not in self._index_by_id:
                raise GuideConfigError(
                    f"Item {q['id']!r}: next_step {target!r} does not exist in {guide_filename}."
                )
            negative_gate = q["negative_answer_gate"]
            answer_gate = q["answer_gate"]
            if negative_gate is not None:
                if answer_gate is not None or not isinstance(negative_gate, dict):
                    raise GuideConfigError(f"Invalid negative answer gate {q['id']!r}.")
                sources = negative_gate.get("items")
                if not isinstance(sources, list):
                    raise GuideConfigError(f"Negative answer gate {q['id']!r} needs a list of screens.")
                self._validate_answer_gate(q, sources, negative_gate.get("if_all_no"))
            if answer_gate is not None:
                required = answer_gate.get("requires") if isinstance(answer_gate, dict) else None
                if not isinstance(required, dict) or any(
                    answer not in ("ja", "nein") for answer in required.values()
                ):
                    raise GuideConfigError(f"Answer gate {q['id']!r} needs required ja/nein answers.")
                self._validate_answer_gate(q, list(required), answer_gate.get("otherwise"))
        if self.literal_delivery:
            register_path = Path(__file__).resolve().parents[1] / "study_content" / "diamond_source_register.json"
            register = json.loads(register_path.read_text(encoding="utf-8"))
            actual = {q["id"]: {"page": q["source_page"], "question": q["text"],
                                "intro": q["intro"] if q["intro_source"] == "pdf" else "",
                                "probes": q["probes"]}
                      for q in self.questions if q["ask"] and q["text_source"] != "study_control"}
            controls = {q["id"]: q["text"] for q in self.questions if q["text_source"] == "study_control"}
            if actual != register["items"] or controls != register["study_controls"]:
                raise GuideConfigError("Clinical wording or study control differs from the DIAMOND source register.")
        self._original_questions = copy.deepcopy(self.questions)

        self.reset()
        self.opening_question = self.current_question()

    def _validate_answer_gate(self, item: dict, sources: list, target: str | None) -> None:
        index = self._index_by_id[item["id"]]
        if item["ask"]:
            raise GuideConfigError(f"Answer gate {item['id']!r} must be a non-interactive item.")
        self._validate_screen_sources(item, sources)
        if target != END_MARKER and (
            not isinstance(target, str) or self._index_by_id.get(target, -1) <= index
        ):
            raise GuideConfigError(f"Answer gate {item['id']!r} needs a later target or END.")

    def _validate_screen_sources(self, item: dict, sources: list) -> None:
        index = self._index_by_id[item["id"]]
        if not isinstance(sources, list) or not sources or any(
            not isinstance(source, str)
            or self._index_by_id.get(source, index) >= index
            or not self.questions[self._index_by_id[source]]["binary_screen"]
            for source in sources
        ):
            raise GuideConfigError(f"Routing item {item['id']!r} needs earlier binary screens.")

    # ------------------------------------------------------------------
    # Current position
    # ------------------------------------------------------------------
    def current_question(self) -> dict | None:
        """Return the item that should be asked right now, or None if the guide is finished."""
        if self._current_index >= len(self.questions):
            return None
        return self.questions[self._current_index]

    def is_finished(self) -> bool:
        """True once the interview has reached its end (all items or next_step END)."""
        return self._current_index >= len(self.questions)

    def next_item_id(self) -> str | None:
        """
        The configured successor of the current item: its next_step if set,
        otherwise the next item in file order. Returns None for the end.
        Used by the Orchestrator to validate a proposed advance/branch.
        """
        question = self.current_question()
        if question is None:
            return None
        target = question.get("next_step")
        if target == END_MARKER:
            return None
        if target:
            return target
        nxt = self._current_index + 1
        return self.questions[nxt]["id"] if nxt < len(self.questions) else None

    def has_item(self, item_id: str) -> bool:
        """True if item_id exists in this guide (transition validation)."""
        return item_id in self._index_by_id

    def advance(self) -> dict | None:
        """
        Move to the configured next item (next_step, else file order) and
        reset all per-item state.

        Returns:
            The new current item, or None if the guide is now finished.
        """
        return self._move_to(self.next_item_id())

    def _move_to(self, item_id: str | None) -> dict | None:
        """
        Jump to item_id (None = end of interview), reset per-item state and
        automatically process any items the chatbot does not ask (see
        _process_non_interactive()). Returns the next item to ASK, or None.
        """
        self._current_index = self._index_by_id[item_id] if item_id else len(self.questions)
        self._reset_item_state()
        self._skip_non_interactive()
        return self.current_question()

    def _skip_non_interactive(self) -> None:
        """Record and pass over consecutive non-interactive items."""
        guard = 0
        answers = None

        while item := self.current_question():
            if self.literal_delivery and item["id"] == "D_PREVIOUS_EPISODE_COUNT":
                if any(record["item_id"] == "D_EPISODE_COUNT" for record in self.records):
                    self.records.append(dict(item_id=item["id"], status="not_asked", source_page=45,
                                             not_asked_reason="episode_count_already_presented"))
                    self._current_index += 1
                    self._reset_item_state()
                    continue
            if self.literal_delivery and item["id"] == "D_CHRONIC_COMPARISON":
                eligible = None
                mood = self._screen_answers().get("D_LOW_MOOD")
                source_met = (
                    mood == "ja" if item["requires_screen_yes"] else mood != "nein"
                )
                if self.clinical_reviewer and source_met:
                    eligible = self.clinical_reviewer(45, 0, "Ist eine anhaltende depressive Störung diagnostiziert?", self.records)
                if eligible != "ja":
                    self.records.append(dict(item_id=item["id"], status="not_asked", source_page=45,
                                             not_asked_reason="conditional_question", prerequisite=eligible or "unconfirmed"))
                    self._current_index += 1
                    self._reset_item_state()
                    continue
            if self.literal_delivery and item["id"].startswith("B2_LAST_MONTH_"):
                from agents.printed_routes import bipolar_ii_severity_due
                if not bipolar_ii_severity_due(self.records):
                    self.records.append(dict(item_id=item["id"], status="not_asked", source_page=52,
                                             not_asked_reason="conditional_question"))
                    self._current_index += 1
                    self._reset_item_state()
                    continue
            earlier = item["optional_followup_answered_by"]
            earlier_refused = earlier and any(
                record["item_id"] == earlier and record.get("skip_reason") == "refused"
                for record in self.records
            )
            if earlier and (earlier_refused or self._screen_answers().get(earlier) in ("ja", "nein")):
                record = {
                    "item_id": item["id"],
                    "criterion_id": item["criterion_id"],
                    "criterion_code": item["criterion_code"],
                    "source_page": item["source_page"],
                    "status": "not_asked",
                    "not_asked_reason": (
                        "optional_followup_previously_refused" if earlier_refused
                        else "optional_followup_already_answered"
                    ),
                    "answered_by": earlier,
                }
                # The earlier episode's printed decision still runs using its own evidence.
                # The current-period answer is never copied as an earlier-episode judgment.
                self.records.append(record)
                target = self._apply_printed_decision(item, record, self._successor_of(item))
                self._current_index = self._index_by_id[target] if target else len(self.questions)
                self._reset_item_state()
                continue
            source = item["requires_screen_yes"] or item["unless_screen_no"]
            if item["ask"] and (evidence := self._covered_date_range(item)):
                self.records.append({
                    "item_id": item["id"],
                    "criterion_id": item["criterion_id"],
                    "criterion_code": item["criterion_code"],
                    "question": item["text"],
                    "source_page": item["source_page"],
                    "status": "not_asked",
                    "not_asked_reason": "date_range_already_answered",
                    "reused_evidence": evidence,
                })
                target = self._successor_of(item)
                self._current_index = self._index_by_id[target] if target else len(self.questions)
                self._reset_item_state()
                continue
            if item["ask"] and not source:
                break
            needs_answers = item["episode_gate"] or source or item["screen_group"] or item["negative_answer_gate"] or item["answer_gate"]
            if answers is None and needs_answers:
                answers = self._screen_answers()
            observed = (answers or {}).get(source)
            if item["ask"] and (observed == "ja" if item["requires_screen_yes"] else observed != "nein"):
                break

            record, target = self._process_non_interactive(item, answers or {})
            self.records.append(record)
            if answers is not None and record.get("screen_answer") in ("ja", "nein"):
                answers[record["item_id"]] = record["screen_answer"]
            self._current_index = self._index_by_id[target] if target else len(self.questions)
            self._reset_item_state()

            guard += 1
            if guard > len(self.questions):
                raise GuideConfigError("Non-interactive items form a loop.")

    def _successor_of(self, item: dict) -> str | None:
        """Configured successor of an item (next_step or file order; None = end)."""
        target = item.get("next_step")
        if target == END_MARKER:
            return None
        if target:
            return target
        nxt = self._index_by_id[item["id"]] + 1
        return self.questions[nxt]["id"] if nxt < len(self.questions) else None

    def _screen_answers(self) -> dict:
        if self.evidence_screening:
            return {
                record["item_id"]: record["screen_answer"]
                for record in self.records
                if record.get("screen_answer") in ("ja", "nein")
                and (
                    record["status"] in ("answered", "screen_group")
                    or record["status"] == "not_asked"
                    and record["screen_answer"] == "nein"
                    and record.get("screen_answer_from")
                )
            }
        return {
            record["item_id"]: explicit_yes_no(record["turns"][0]["answer"])
            for record in self.records
            if record["status"] == "answered" and len(record.get("turns", [])) == 1
        }

    def _process_non_interactive(self, item: dict, answers: dict) -> tuple[dict, str | None]:
        """Record a routing gate or a clinician review item."""
        record = {
            "item_id": item["id"],
            "criterion_id": item.get("criterion_id"),
            "criterion_code": item.get("criterion_code"),
            "criterion": item.get("criterion"),
            "status": "not_asked",
            "not_asked_reason": item.get("not_asked_reason"),
            "note": item.get("note"),
        }
        if item.get("source_page") is not None:
            record["source_page"] = item["source_page"]

        if self.literal_delivery and item.get("not_asked_reason") == "clinical_review":
            from agents.printed_routes import clinician_review
            record.update(self._episode_reviews.get(item["id"])
                          or clinician_review(item["id"], self.records, self.clinical_reviewer))
        target = self._successor_of(item)
        if item["ask"]:
            prerequisite = item["requires_screen_yes"] or item["unless_screen_no"]
            observed = answers.get(prerequisite)
            if item["requires_screen_yes"]:
                record.update(
                    not_asked_reason="required_yes_missing",
                    screen_prerequisite=prerequisite,
                    observed_answer=observed,
                )
            if item["binary_screen"] and observed == "nein":
                record.update(
                    not_asked_reason="earlier_screen_negative",
                    screen_answer="nein",
                    screen_answer_from=prerequisite,
                )
        elif group := item["screen_group"]:
            inputs = {screen: answers.get(screen) for screen in group}
            checked = inputs.values()
            answer = None
            if "ja" in checked:
                answer = "ja"
            elif all(value == "nein" for value in checked):
                answer = "nein"
            record.update(status="screen_group", screen_answer=answer, screen_inputs=inputs)

        negative_gate = item.get("negative_answer_gate")
        answer_gate = item.get("answer_gate")
        if gate := item.get("episode_gate"):
            # Printed pages 48, 52 and 56: severity is asked for a past episode without a current one.
            from agents.printed_routes import clinician_review, episode_status, mania_only_earlier
            prefix = gate["episode"]
            review_id = f"{prefix}_EPISODE_REVIEW"
            if self.clinical_reviewer and review_id not in self._episode_reviews:
                # The clinician decides the episode here, once. The review item reuses the result.
                self._episode_reviews[review_id] = clinician_review(review_id, self.records, self.clinical_reviewer)
            outcomes = self._episode_reviews.get(review_id, {}).get("episode_outcomes")
            status = episode_status(prefix, self.records, answers, outcomes)
            answers = {**answers, **status}
            answer_gate = {"requires": {f"{prefix}_RECENT_EPISODE": "nein", f"{prefix}_PREVIOUS_EPISODE": "ja"},
                           "otherwise": gate["otherwise"]}
            if prefix == "M" and mania_only_earlier(self.records, status, outcomes):
                answers.update(M_RECENT_MANIC_EPISODE="nein")
                answer_gate["requires"] = {"M_RECENT_MANIC_EPISODE": "nein", "M_PREVIOUS_EPISODE": "ja"}
        if negative_gate or answer_gate:
            required = (
                {source: "nein" for source in negative_gate["items"]}
                if negative_gate else answer_gate["requires"]
            )
            context = BranchContext(
                guide_id=self.guide_id,
                guide_version=self.guide_version,
                rule_id=item["id"],
                source_page=item.get("source_page"),
                checks=tuple(ScreenCheck(source, expected, answers.get(source)) for source, expected in required.items()),
                on_match=negative_gate["if_all_no"] if negative_gate else target,
                on_mismatch=answer_gate["otherwise"] if answer_gate else target,
            )
            proposal = self._diagnosis_agent.propose(context)
            if not isinstance(proposal, BranchProposal) or not proposal.applies_to(context):
                raise GuideConfigError(f"Invalid proposal for guide rule {item['id']!r}.")

            met = proposal.condition_met
            target = context.on_match if met else context.on_mismatch
            branch = {
                "rule_id": proposal.rule_id,
                "origin": "project_yaml",
                "checks": [asdict(check) for check in context.checks],
            }
            if self._shadow_branch_agent is not None:
                branch["comparison"] = self._compare_branch(context, proposal)
            record.update(status="gate", gate_met=met, routed_to=target, branch=branch)
        return record, None if target == END_MARKER else target

    def _compare_branch(self, context: BranchContext, executed: BranchProposal) -> dict:
        """Record another module's advice without using it for navigation."""
        try:
            alternative = self._shadow_branch_agent.propose(context)
        except Exception as exc:
            return {"status": "error", "error_type": type(exc).__name__}
        if alternative is None:
            return {"status": "abstained"}
        if not isinstance(alternative, BranchProposal) or not alternative.applies_to(context):
            return {"status": "invalid"}
        return {
            "status": "agreed" if alternative.condition_met == executed.condition_met else "differed",
            "condition_met": alternative.condition_met,
        }

    def presentation_text(self, item: dict | None = None) -> str:
        """Text shown when an item is first presented: optional source intro + question."""
        item = item or self.current_question()
        if item is None:
            return ""
        if self.literal_delivery:
            intro = item["intro"] if item["intro_source"] == "pdf" else ""
            return " ".join(filter(None, (intro, item["text"])))
        label = item["episode_label"] if item["repeat_in_other_items"] else ""
        return " ".join(part for part in (label, item["intro"], item["text"]) if part)

    def _covered_date_range(self, item: dict) -> dict | None:
        """Reuse only an explicit date range for the immediately preceding matching episode."""
        if not item["date_range_from"] or not self.records:
            return None
        record = self.records[-1]
        if record["item_id"] != item["date_range_from"] or record["status"] != "answered":
            return None
        turns = record["turns"]
        answer = turns[-1]["answer"] if turns else ""
        match = _EPISODE_DATE_RANGE.search(answer.strip())
        if item["id"].endswith("RECENT_DATES"):
            from agents.printed_routes import previous_period_only
            if previous_period_only(answer):
                return None  # the same check as for a direct answer: these dates lie before the last month
        if match and len(re.findall(_GERMAN_DATE, answer, re.IGNORECASE)) == 2:
            return {"item_id": record["item_id"], "turn": len(turns), "quote": match[1]}
        return None

    @staticmethod
    def episode_label(item: dict) -> str:
        """Frame the question by its explicit timeframe before falling back to section context."""
        if item["explicit_current_timeframe"] and (item["episode_scope"] or "").endswith("_previous"):
            return "Jetzt geht es um den letzten Monat."
        return item["episode_label"]

    def episode_context(self, item: dict) -> str:
        """Supply bounded evidence from earlier items within this interview episode."""
        scope = item["episode_scope"]
        if not scope:
            return ""
        label = self.episode_label(item)
        if label != item["episode_label"]:
            return label
        evidence = []
        for record in self.records:
            original = self.questions[self._index_by_id[record["item_id"]]]
            if original["episode_scope"] != scope or original["safety_relevant"]:
                continue
            quote = record.get("reused_evidence", {}).get("quote")
            if record["status"] == "answered":
                quote = record.get("judgment", {}).get("evidence_quote")
            if quote and 1 <= len(quote) <= 360:
                evidence.append(f"{original['id']}: {quote}")
        return "\n".join([item["episode_label"], *evidence[:2], *evidence[max(2, len(evidence) - 3):]])

    def _reset_item_state(self) -> None:
        """Clear everything that belongs to the current item only."""
        self._awaiting_followup_answer = False
        self._followup_used_for_current = False
        self.pending_followup_text = None
        #EMSAG new parameters were added:
        self._clarifications_used_for_current = 0
        self._pending_followup_kind = None
        #EMSAG new parameters were added:
        # What the participant has said about the CURRENT item, in order,
        # paired with the prompt they were answering. Given to the Judgment
        # Agent so a clarification answer is judged together with the first
        # answer, not in isolation.
        self.item_turns: list[dict] = []
        self.item_answer: str | None = None
        self.item_details: dict[str, str] = {}
        self.pending_detail: dict | None = None
        self.unresolved_replies = 0
        self.off_topic_replies = 0
        self.safety_rechecked = False
        self.turns_without_answer: set[int] = set()
        self.detail_turns: dict[int, str] = {}  # reply position -> follow-up detail it was about
        self.free_question_pending = False  # the open follow-up was written by the model
        self.consecutive_system_errors = 0
        # EMSAG: Track unsuccessful attempts separately by response type.
        self._interaction_counts = {
                "redirect": 0,
                "unclear": 0,
                "clarify": 0,
                "rephrase": 0,
                "gentle": 0,
    }

    # ------------------------------------------------------------------
    # Legacy single follow-up (kept for compatibility with older code/tests)
    # ------------------------------------------------------------------
    def start_followup(self, followup_text: str) -> None:
        """Record that a (legacy) follow-up question was asked for the current item."""
        self._awaiting_followup_answer = True
        self._followup_used_for_current = True
        self.pending_followup_text = followup_text
        self._pending_followup_kind = "followup"

    def is_awaiting_followup_answer(self) -> bool:
        """True if the participant's next answer responds to a follow-up/clarification."""
        return self._awaiting_followup_answer

    def followup_already_used(self) -> bool:
        """True if the legacy follow-up has already been used for the current item."""
        return self._followup_used_for_current

    # ------------------------------------------------------------------
    # Clarification budget
    # ------------------------------------------------------------------
    def max_clarifications(self) -> int:
        """Configured clarification budget of the current item (0 if clarification is disabled)."""
        question = self.current_question()
        if question is None or not question.get("allow_clarification", True):
            return 0
        return question.get("max_clarifications", self.default_max_clarifications)

    def current_clarification_count(self) -> int:
        """Number of clarifications/reformulations already used for the current item."""
        return self._clarifications_used_for_current

    def current_interaction_count(self, kind: str) -> int:
        """Return the number of previous follow-ups for this interaction type."""
        return self._interaction_counts.get(kind, 0)

    def clarification_limit_reached(self) -> bool:
        """True if no further clarification is permitted for the current item."""
        return self._clarifications_used_for_current >= self.max_clarifications()

    #EMSAG: RT01: Clarification Request should not cut the budget
    # EMSAG: RT01: Allow unlimited clarification and rephrasing.
    def start_clarification(
        self,
        clarification_text: str,
        kind: str = "clarification",
    ) -> bool:
        """
        Store a clarification only if the current item's follow-up budget
        permits another attempt.
        """
        question = self.current_question()

        if question is None:
            return False

   
        if not question.get("allow_clarification", True):
            return False

        # The numeric legacy budget does not block clarifications.
        # Off-topic and cannot-answer limits are enforced by navigation
        # using their separate interaction counters.
        self._clarifications_used_for_current += 1

        if kind in self._interaction_counts:
            self._interaction_counts[kind] += 1

        self._awaiting_followup_answer = True
        self._pending_followup_kind = kind
        self.pending_followup_text = clarification_text

        return True


    #EMSAG: RT01: Clarification Request should not cut the budget
    def pending_kind(self) -> str | None:
        """Kind of the pending clarification (public accessor; replaces reading _pending_followup_kind)."""
        return self._pending_followup_kind

    def clear_followup(self) -> None:
        """Clear the pending follow-up/clarification without advancing."""
        self._awaiting_followup_answer = False
        self.pending_followup_text = None
        self._pending_followup_kind = None

    # ------------------------------------------------------------------
    # Per-item evidence and records
    # ------------------------------------------------------------------
    def active_prompt_text(self) -> str:
        """The text the participant is currently answering (clarification if pending, else the item)."""
        question = self.current_question()
        if question is None:
            return ""
        return self.pending_followup_text or self.presentation_text(question)

    def record_participant_turn(self, answer_text: str) -> None:
        """Store one participant message for the current item, with the prompt it answered."""
        self.item_turns.append({"prompt": self.active_prompt_text(), "answer": answer_text})

    def finish_item(self, record: dict, next_item_id: str | None) -> dict | None:
        """
        Close the current item with a record and move to next_item_id.

        The Orchestrator must have validated next_item_id already (it must
        be None for the end, or an existing item id).

        Args:
            record: The item outcome (see session_record.build_item_record()).
            next_item_id: The validated successor.

        Returns:
            The new current item or None at the end.
        """
        self.records.append(record)
        next_item_id = self._apply_printed_decision(self.current_question(), record, next_item_id)
        return self._move_to(next_item_id)

    def _apply_printed_decision(self, item: dict, record: dict, next_item_id: str | None) -> str | None:
        if self.literal_delivery:
            from agents.printed_routes import printed_successor

            destination, review = printed_successor(item, self.records, next_item_id, self.clinical_reviewer)
            configured_next = self.questions[self._index_by_id[next_item_id]] if next_item_id else None
            if review and review["outcome"] == "ja" and configured_next and configured_next["answer_gate"]:
                # An optional clinician decision must not bypass a participant-answer prerequisite.
                destination = next_item_id
            if review:
                record["printed_decision"] = dict(review, destination=destination)
            next_item_id = destination
        return next_item_id

    def is_stock_acknowledgement(self, text: str) -> bool:
        """True for the guide's rotating feedback phrases, False for a reply-specific sentence."""
        return text in self._acknowledgements

    def next_message(self, key: str) -> str:
        """The fixed text for this key, alternating with the guide's alternatives."""
        options = [self.messages[key], *self._message_alternatives.get(key, [])]
        index = self._message_index.get(key, 0)
        self._message_index[key] = index + 1
        return options[index % len(options)]

    def next_acknowledgement(self, candidate: str = "", empathic: tuple[str, ...] = ()) -> str:
        """Rotate through the guide's feedback phrases within this interview.

        `empathic` replaces an unusable candidate after a stated burden, so the same
        sentence is not repeated within the last three replies.
        """
        # EMSAG: Avoid repetitive and interpretive acknowledgements.
        if self.literal_delivery and self.language == "de":
            opening = candidate.casefold()

            if opening.startswith("das klingt"):
                interpretation = re.match(
                    r"^das klingt(?:,?\s+als\b|"
                    r"\s+nach einer (?:klaren|eindeutigen) (?:aussage|antwort)\b|"
                    r"\s+nach\b.*\b(?:ruhig|normal|entspannt|stabil|unauffällig)\w*"
                    r"\s+(?:zeit|phase|stimmung|verlauf|alltag)\b)",
                    opening,
                )

                repeated = any(
                    text.startswith("das klingt")
                    for text in self._recent_acknowledgements
                )

                if interpretation or repeated:
                    candidate = ""

        if not candidate:
            candidate = next((text for text in empathic
                              if text.casefold() not in self._recent_acknowledgements), "")
        if candidate and candidate.casefold() not in self._recent_acknowledgements:
            text = candidate
        else:
            for _ in self._acknowledgements:
                text = self._acknowledgements[self._acknowledgement_index]
                self._acknowledgement_index = (self._acknowledgement_index + 1) % len(self._acknowledgements)
                if text.casefold() not in self._recent_acknowledgements:
                    break
        self._recent_acknowledgements = [*self._recent_acknowledgements[-2:], text.casefold()]
        return text

    # Fixed parts that never change during an interview.
    _NOT_IN_SNAPSHOT = ("_original_questions", "shadow_branch_agent", "clinical_reviewer")

    def snapshot(self) -> dict:
        """Copy of the interview state before a reply, for restore() if the reply cannot be stored."""
        return copy.deepcopy({key: value for key, value in vars(self).items() if key not in self._NOT_IN_SNAPSHOT})

    def restore(self, snapshot: dict) -> None:
        """Go back to the question that was open before the reply."""
        vars(self).update(snapshot)

    def end_early(self, record: dict | None = None) -> None:
        """The participant stops. Not a regular completion; the open question is no answer (MAGI-38)."""
        if self.is_finished():
            return
        if record is not None:
            self.records.append(record)
        self.ended_early = True
        self.paused = self.safety_paused = False  # over, not waiting; the pause stays in the system events
        self._move_to(None)

    def reset(self) -> None:
        """Start a clean interview using the original guide configuration."""

        # Restore the original question configuration before starting a new
        # participant session.
        self.questions = copy.deepcopy(self._original_questions)

        self._current_index = 0
        self._acknowledgement_index = 0
        self._message_index = {}
        self._recent_acknowledgements: list[str] = []
        self.shown_episode_label = ""
        self.records: list[dict] = []
        self._episode_reviews: dict[str, dict] = {}
        self.paused = False
        self.safety_paused = False
        self.ended_early = False
        self._reset_item_state()
        self._skip_non_interactive()
