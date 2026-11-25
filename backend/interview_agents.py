"""
INTERVIEW AGENTS — THE AGENT INTERFACES AND THE PHASE 2.5 STUBS
================================================================
RECONSTRUCTION_PLAN.md, Phase 2, step 2.5 — "Supervisor skeleton with
stub agents".

The pipeline shape (fixed before any real LLM is wired in, Phase 3):

    Interventionsmonitor -> abort check -> Diagnostiker -> Navigator
    -> Sprecher -> Validator -> Output

The Navigator (backend/interview_navigator.py) is a deterministic tool,
not an agent — it has no interface here. The other components are
pluggable behind the four agent protocols below; the deterministic
stubs are the DEFAULT wiring of the Supervisor:

    * PassthroughMonitor — the pass-through Monitor stub: it checks the
      input and NEVER fires a signal (Phase 4 wires the keyword/LLM
      detection of the three separate typed signals).
    * StubDiagnostiker   — the Diagnostiker stub: "answer recorded, no
      criterion change" — it reports the answer CLEAR, extracts no
      navigation values, documents no meaning-unit mapping, proposes no
      criterion updates and makes no next-question choice (the
      deterministic fallback ordering applies; the LLM implementation,
      Phase 3.2, is backend/interview_diagnostiker.py — the stub stays
      the pure/deterministic DEFAULT wiring).
    * VerbatimSprecher   — the verbatim Sprecher stub: it returns the
      released content UNCHANGED (mode=VERBATIM, the explicit
      non-default configuration); the LLM implementation (Phase 3.3)
      is backend/interview_sprecher.py — the stub stays the
      pure/deterministic DEFAULT wiring.
    * AllowAllValidator  — the allow-all Validator stub: it releases
      every version (ALLOW); the LLM implementation (Phase 3.4) is
      backend/interview_validator.py — the deterministic pre-checks
      (role claims, diagnostic wording, transparency, the WInf-inspired
      acknowledgement checks) plus the semantic LLM meaning-fidelity
      check, fail-closed.

The OUTPUT layer is a pluggable port (OutputPort): in this step the
default InMemoryOutputPort only records what the pipeline handed over
(Phase 5 wires the real delivery protocol: reservation, ACK,
retransmission — the modality adapters themselves are untouched).

All stubs are PURE and deterministic: no LLM, no I/O. Their outputs are
the contracts' boundary types (contracts.py); the Supervisor applies
them (it remains the sole writer of the run state).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from contracts import (
    AnswerClarity,
    ApprovedContentPackage,
    ContentPiece,
    EpisodeDeclaration,
    EpisodeIdentityAssessment,
    InputIntent,
    MonitorResult,
    Modality,
    NavigationAssessment,
    QuestionCandidateSet,
    SpeakerMode,
    SpeakerOutput,
    StudyCondition,
    ValidationAspect,
    ValidationDecision,
    ValidationOutcome,
)


# ---------------------------------------------------------------------------
# the delivery handed to the output layer (one released content piece)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Delivery:
    """
    One released piece of participant-facing content the Supervisor
    hands to the output layer. `delivery_id` is the delivery protocol's
    identifier (contracts.delivery_id: <run_id>__dNNN); the output
    layer ACKs THIS id when the participant has seen/heard the content
    (Phase 5). `question_id` is the question the delivery delivers —
    None for terminal content (closing, abort closing, out-of-scope
    hand-over, safety hint).
    """

    run_id: str
    delivery_id: str
    turn_id: str | None
    modality: Modality
    content: ContentPiece
    question_id: str | None = None


# ---------------------------------------------------------------------------
# the agent protocols (the interfaces the real LLM agents implement)
# ---------------------------------------------------------------------------


@runtime_checkable
class InterventionsMonitor(Protocol):
    """
    The Interventionsmonitor: checks EVERY participant input BEFORE
    regular interview processing. Returns a MonitorResult with the
    fired signals as the three SEPARATE typed signals (SuicidalitySignal
    / AbortRequestSignal / PromptInjectionSignal — never merged into one
    safety score; an empty signal tuple means nothing fired) AND the
    input's INTENT (contracts.InputIntent — WInf-inspired: the intent
    measurement lives HERE, because the monitor is the component that
    sees every input before the regular processing; the Diagnostiker
    only evaluates an answer against the delivered question). The
    intent drives the Supervisor's deterministic steering reactions
    (interview_navigator.steering_decision) — clarification_request /
    cannot_answer / refusal / off_topic / unclear, the default ANSWER.
    """

    def check(
        self, run_id: str, turn_id: str, transcript: str
    ) -> MonitorResult:
        """Check one participant input (the typed text or the transcript)."""
        ...


@dataclass(frozen=True)
class DiagnostikerContext:
    """
    The per-turn context the pipeline hands to the Diagnostiker for ONE
    answer (Phase 3.2): everything the answer evaluation needs beyond
    the raw transcript and the Navigator's candidate set —

      * the delivered question (the rendered text the participant was
        asked, the answer type) and its REQUIRED MEANING UNITS (the
        extraction contract: the LLM documents the mapping between the
        units and what it took out of the answer(s) to answer them),
      * the definition's declared navigation values (the only values
        the LLM may extract),
      * the RE-ASK STATE of the question (WInf-inspired: the kind of
        the last steering re-ask — clarify / redirect / gentle /
        rephrase / skip_probe — and the per-kind attempt counters; a
        re-asked answer is evaluated TOGETHER WITH the participant's
        earlier answers for this question — the item-turn history,
        WInf `item_turns`: the clarification completes the first
        answer, it does not replace it),
      * the ACTIVE EPISODE context (the Diagnostiker is the only LLM
        that interacts with the interview as a whole: the episode's
        natural-language window rule is carried into its prompts).

    The input's INTENT is deliberately NOT part of this context: it is
    measured by the Interventionsmonitor and consumed by the
    deterministic steering table, so the Diagnostiker stays a pure
    answer evaluator (plan, Phase 3, step 3.2).
    """

    # the delivered question: the rendered text (the {text tokens}
    # filled from the run's state) the participant was asked.
    question_id: str
    question_text: str
    # the definition's answer type of the question ("boolean" /
    # "number" / "string").
    answer_type: str
    # the question's required meaning units ((id, description), in
    # definition order) — the extraction contract (Phase 3.2).
    meaning_units: tuple[tuple[str, str], ...] = ()
    # the definition's declared navigation values ((name, type)) —
    # the only values the evaluation may extract.
    declared_values: tuple[tuple[str, str], ...] = ()
    # (WInf-inspired) the re-ask state of the question in the current
    # round: is_revised — the question was already re-asked (a REVISED
    # cycle is in flight); last_reask_kind — the wire value of the kind
    # of the LAST steering re-ask (None for a first-time ask);
    # reask_counts — the per-kind attempt counters (the kind's wire
    # value -> the number of re-asks of that kind already given).
    is_revised: bool = False
    last_reask_kind: str | None = None
    reask_counts: dict[str, int] = field(default_factory=dict)
    # (WInf-inspired) the item-turn history: the participant's EARLIER
    # answers for THIS question in the current round ((turn_id,
    # transcript), in order) — a re-asked answer is evaluated together
    # with them (the clarification completes the first answer, it does
    # not replace it). The unedited answers are documented
    # independently by the input events — this is the prompt context
    # only.
    item_turns: tuple[tuple[str, str], ...] = ()
    # the active episode context (None for its parts when the run has
    # no episode registry entry for the active episode):
    active_episode_id: str | None = None
    episode_kind: str | None = None  # "now" / "past"
    episode_label: str | None = None
    episode_aliases: tuple[str, ...] = ()
    episode_window_days: int | None = None
    # the episode's natural-language rule (the now-episode window rule,
    # the design addendum: "the binding is by the prompts, not by this
    # code").
    episode_rule: str | None = None


@runtime_checkable
class Diagnostiker(Protocol):
    """
    The Diagnostiker: evaluates an answer only as far as the steering
    decision requires — answer clarity, the navigation-relevant values,
    the documented mapping between the question's required meaning
    units and what was taken out of the answer(s) to answer them
    (Phase 3.2), and (optionally) the choice of the contextually best
    next question. Its `next_question_id` must be one of the candidates
    of the QuestionCandidateSet handed over — the restriction is
    enforced by the pipeline (the Supervisor), not by this interface.
    `context` carries the evaluation context (DiagnostikerContext —
    the meaning units, the re-ask state and the item-turn history
    (WInf-inspired), the episode context); the input's INTENT is NOT
    part of it (the monitor measures it; the deterministic steering
    table consumes it).

    Second prompt mode (RECONSTRUCTION_PLAN.md Phase 3 — the
    NAVIGATION prompt mode): the episode-identity judgment. The
    Diagnostiker is the only LLM that interacts with the interview as
    a whole — it judges whether a newly declared (dynamic) past
    episode refers to the SAME real episode as one of the already
    declared ones (its verdict arrives as the Navigator's
    EpisodeDecision and is applied by the Supervisor through the
    run's episode-registry operations — a "same" verdict merges the
    declarations, the earlier one canonical).
    """

    def assess(
        self,
        run_id: str,
        turn_id: str,
        question_id: str,
        transcript: str,
        candidates: QuestionCandidateSet,
        context: DiagnostikerContext,
    ) -> NavigationAssessment:
        """
        Evaluate one participant answer for the delivered question
        (Phase 3.2: with the meaning-unit mapping and the re-ask /
        item-turn context).
        """
        ...

    def judge_episode_identity(
        self,
        run_id: str,
        turn_id: str,
        new_episode: EpisodeDeclaration,
        existing_episodes: tuple[EpisodeDeclaration, ...],
    ) -> EpisodeIdentityAssessment:
        """
        Judge the identity of a newly declared (dynamic) past episode
        (the NAVIGATION prompt mode): does it refer to the SAME real
        episode as one of the already declared ones
        (`existing_episodes`)? `same_episode_id` is one of the
        handed-over ids or None (a distinct, new episode) — the
        membership restriction is enforced by the pipeline (the
        Supervisor), not by this interface.
        """
        ...


@runtime_checkable
class Sprecher(Protocol):
    """
    The Sprecher: reformulates the content released by the Diagnostiker
    and Navigator to sound more natural without changing diagnostically
    relevant meaning. `revision_instructions` carries the Validator's
    bounded-revision instructions (None on the first round).
    """

    def speak(
        self,
        package: ApprovedContentPackage,
        revision_instructions: str | None = None,
    ) -> SpeakerOutput:
        """Produce the spoken version of one approved content package."""
        ...


@runtime_checkable
class Validator(Protocol):
    """
    The semantic Validator: the binding exit control on the
    Sprecher's version (meaning fidelity, transparency, role
    conformance, non-diagnosis, patient safety, and — WInf-inspired,
    the plan's step 3.4 target spec — the acknowledgement aspect).
    ALLOW / REVISE / BLOCK; fail-closed — any internal error is a
    BLOCK.
    """

    def validate(
        self,
        output: SpeakerOutput,
        condition: StudyCondition | None = None,
        package: ApprovedContentPackage | None = None,
    ) -> ValidationDecision:
        """
        Decide on one SpeakerOutput. The study condition is the
        transparency/role constraint to check against; the package is
        the ORIGINAL approved content of this turn — the reference the
        LLM implementation (Phase 3.4, backend/interview_validator.py)
        checks the reformulation against for the semantic
        meaning-fidelity check (and the WInf-inspired acknowledgement
        checks, which read the participant's preceding input from it).
        None for implementations that do not need it (the stubs).
        """
        ...


@runtime_checkable
class OutputPort(Protocol):
    """
    The OUTPUT layer's port: receives the released content and gets it
    to the participant (text / TTS / avatar). In step 2.5 the default
    implementation only records the delivery; the delivery protocol
    (reservation, ACK, retransmission) arrives with Phase 5.
    """

    def deliver(self, delivery: Delivery) -> None:
        """Hand over one released delivery (the server-side send)."""
        ...

# ---------------------------------------------------------------------------
# the deterministic stubs (the default wiring, step 2.5)
# ---------------------------------------------------------------------------


class PassthroughMonitor:
    """
    The pass-through Monitor stub: it performs the check but NEVER
    fires a signal and classifies EVERY input as ANSWER — the
    pipeline's intervention shape (the typed signals, the abort check,
    the safety reactions) and the steering shape (the intent-driven
    reactions) both stay exercisable by injection, while the default
    flow is unobstructed (the steering table degrades to the classic
    clarity-only path). Phase 4 wires the real detection: the keyword /
    LLM signal layers AND the intent classification (WInf-inspired).
    """

    def check(
        self, run_id: str, turn_id: str, transcript: str
    ) -> MonitorResult:
        return MonitorResult(
            signals=(), intent=InputIntent.ANSWER
        )


class StubDiagnostiker:
    """
    The Diagnostiker stub: "answer recorded, no criterion change". It
    reports every answer CLEAR, extracts no navigation values,
    documents no meaning-unit mapping, proposes no criterion updates
    and makes no next-question choice — the interview advances via the
    Navigator's deterministic fallback ordering (postorder + the
    definition's jumps). Its episode-identity judgment is the
    deterministic conservative default: every newly declared episode
    is a NEW episode (the stub never merges — the LLM implementation,
    Phase 3, is backend/interview_diagnostiker.py). It stays the
    pure/deterministic DEFAULT wiring.
    """

    def assess(
        self,
        run_id: str,
        turn_id: str,
        question_id: str,
        transcript: str,
        candidates: QuestionCandidateSet,
        context: DiagnostikerContext,
    ) -> NavigationAssessment:
        return NavigationAssessment(
            run_id=run_id,
            turn_id=turn_id,
            answer_clarity=AnswerClarity.CLEAR,
            navigation_values={},
            meaning_unit_extractions=[],
            criterion_updates=[],
            next_question_id=None,
            selection_reason=(
                f"diagnostiker stub: answer to {question_id} recorded, "
                "no criterion change (the LLM implementation, Phase 3.2, "
                "is backend/interview_diagnostiker.py)"
            ),
        )

    def judge_episode_identity(
        self,
        run_id: str,
        turn_id: str,
        new_episode: EpisodeDeclaration,
        existing_episodes: tuple[EpisodeDeclaration, ...],
    ) -> EpisodeIdentityAssessment:
        """
        The deterministic identity judgment (the conservative
        default): the newly declared episode is a NEW episode — the
        stub never merges (a wrong merge would silently skip the
        re-ask; the LLM implementation, Phase 3, is backend/
        interview_diagnostiker.py).
        """
        return EpisodeIdentityAssessment(
            run_id=run_id,
            turn_id=turn_id,
            same_episode_id=None,
            reasoning=(
                f"diagnostiker stub: no LLM identity judgment - the "
                f"declaration {new_episode.id} is treated as a NEW "
                "episode (the deterministic conservative default; the "
                "stub never merges)"
            ),
        )


class VerbatimSprecher:
    """
    The verbatim Sprecher stub: it returns the released content
    UNCHANGED (mode=VERBATIM, the pieces as handed over) — the
    explicit non-default configuration of the target architecture
    (the LLM implementation, Phase 3.3, is backend/\
interview_sprecher.py — the stub stays the deterministic DEFAULT
    wiring; the stub keeps the same speak() signature so the
    Supervisor's delivery chain does not change).
    """

    def speak(
        self,
        package: ApprovedContentPackage,
        revision_instructions: str | None = None,
    ) -> SpeakerOutput:
        return SpeakerOutput(
            run_id=package.run_id,
            turn_id=package.turn_id,
            mode=SpeakerMode.VERBATIM,
            content=list(package.content),
        )


class AllowAllValidator:
    """
    The allow-all Validator stub: it releases every version (ALLOW,
    all aspects nominally checked, no reasons); the LLM implementation
    (Phase 3.4, the real deterministic pre-checks + the semantic LLM
    meaning-fidelity check, fail-closed) is backend/
    interview_validator.py — the stub stays the pure/deterministic
    DEFAULT wiring (like the other stubs, it keeps the same
    validate() signature so the Supervisor's delivery chain does not
    change).
    """

    def validate(
        self,
        output: SpeakerOutput,
        condition: StudyCondition | None = None,
        package: ApprovedContentPackage | None = None,
    ) -> ValidationDecision:
        return ValidationDecision(
            run_id=output.run_id,
            turn_id=output.turn_id,
            outcome=ValidationOutcome.ALLOW,
            reasons=[],
            checked_aspects=list(ValidationAspect),
            revision_instructions=None,
            canonical_fallback_used=False,
        )


class InMemoryOutputPort:
    """
    The default output port (step 2.5): it records the deliveries the
    pipeline hands over, so the terminal-mode UI and the tests can see
    what was released. Phase 5 replaces it with the real delivery
    protocol (the modality adapters stay untouched).
    """

    def __init__(self) -> None:
        self.deliveries: list[Delivery] = []

    def deliver(self, delivery: Delivery) -> None:
        self.deliveries.append(delivery)

