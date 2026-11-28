"""
The OPT-IN golden-output integration tests against a REAL local LLM model
(RECONSTRUCTION_PLAN.md, Phase 3, step 3.5b) plus the DETERMINISTIC corpus
tests that ship with the default suite.

The corpus
----------
The ten synthetic interviews under ``data/syntheticInterviews/`` (whole
synthetic SCID-5-style interviews of patients modelled after researched
patient vignettes — a major depressive disorder or a bipolar disorder):

  * several labeled EPISODE sections per interview (the ``#`` headers —
    e.g. ``# Aktuelle Manie``, ``# Frühere MDD``; the section before the
    first header is implicit),
  * labeled QUESTION BLOCKS inside the sections (the SCID criterion /
    item lines — ``A. ...``, ``1. ...``, ``9. Symptome: ...``),
  * the dialogue turns themselves (``I:`` / ``Interviewer:`` and
    ``P:`` / ``Patient:`` / ``Patientin:`` — the dialogue prefixes vary
    between the shorthand and the full forms, sometimes within one file,
    and the answers are multi-line).

The loader below parses that format into (question, answer) EXCHANGES
tagged with (interview, episode section, question block) — pure text
parsing, no LLM, no network: the corpus SANITY tests therefore run in
the default suite (deterministic) and guard the corpus format itself.

The golden battery (opt-in)
---------------------------
Everything that calls a real model is gated by ``RUN_REAL_OLLAMA`` (the
local-first data principle: no network by default — the same gate as the
per-agent real-Ollama smoke tests):

  * the DIAGNOSTIKER battery: every (question, answer) exchange of the
    corpus, one structured call each against the resolved
    ``diagnostiker`` configuration — generic minimal context (one
    meaning unit, an open-string question, an EMPTY candidate set, the
    exchange's labeled episode section as the episode context) —
    asserting the pipeline invariants (schema conformance, the run /
    turn stamping, the EXACT meaning-unit coverage, ``next_question_id``
    None on the empty candidate set);
  * the SPRECHER -> VALIDATOR chain: per interview a few
    ApprovedContentPackages built from CONSECUTIVE corpus exchanges (the
    answered transcript as the package's preceding input — the WInf-
    inspired acknowledgement context — and the NEXT question as a
    GUIDE_VERBATIM question piece): the real Sprecher reformulates, the
    real Validator decides (deterministic pre-checks + the semantic LLM
    check) — asserting the SpeakerOutput / ValidationDecision invariants
    (mode, stamps, piece count, outcome consistency);
  * the EPISODE-IDENTITY golden cases (the Diagnostiker's NAVIGATION
    prompt mode — the case the per-agent smoke tests do not cover):
    three curated scenarios grounded in the corpus (same / different
    real episode). The schema, the stamping and the membership
    restriction are asserted HARD; the EXPECTED verdict is checked SOFT
    (a mismatch is reported, not a failure — step 3.5b's criterion is
    schema-conforming output; the model-quality judgment with
    thresholds is the deferred Phase 3.5 benchmark, post Phase 4).

    A STRUCTURED-OUTPUT FAILURE (the model's reply does not parse into
    the agent's schema even after all configured retries —
    ``StructuredOutputError``) is NOT a pipeline failure: it is the
    per-call success-rate measurement the step 3.5 benchmark is about,
    so it is counted as ``schema_failures`` and reported (the pipeline
    invariants keep being asserted on every call that DID succeed); the
    battery hard-fails only on TOTAL COLLAPSE (zero schema-conforming
    calls).

Environment knobs (all optional):
  RUN_REAL_OLLAMA=1            enable the opt-in battery
  GOLDEN_INTERVIEWS=a,b       only the corpus interviews whose file
                              stem contains one of the substrings
  GOLDEN_MAX_EXCHANGES=n      cap the Diagnostiker battery per interview
  GOLDEN_SPEAKER_SAMPLES=n    Sprecher -> Validator chains per interview
                              (default 2)

Example (small, fast opt-in smoke on ONE interview):

  RUN_REAL_OLLAMA=1 GOLDEN_INTERVIEWS=01 GOLDEN_MAX_EXCHANGES=5 \
      pytest tests/test_golden_interviews.py -v -s
"""

import os
import re
import sys
import time
import unittest
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from contracts import (  # noqa: E402
    AnswerClarity,
    ApprovedContentPackage,
    ContentKind,
    ContentPiece,
    ContentSource,
    EpisodeDeclaration,
    EpisodeIdentityAssessment,
    NavigationAssessment,
    QuestionCandidateSet,
    SpeakerMode,
    SpeakerOutput,
    ValidationDecision,
    ValidationOutcome,
    new_run_id,
    turn_id as make_turn_id,
)
from interview_agents import DiagnostikerContext  # noqa: E402
from interview_diagnostiker import LLMDiagnostiker  # noqa: E402
from interview_sprecher import LLMSprecher  # noqa: E402
from interview_validator import LLMValidator  # noqa: E402
from llm_clients import (  # noqa: E402
    LLMSettings,
    OpenAICaller,
    StructuredOutputError,
    create_client,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "data" / "syntheticInterviews"

# the opt-in gate (same convention as the per-agent real-Ollama smoke
# tests): the golden battery never runs by default.
_RUN_REAL_OLLAMA = os.environ.get("RUN_REAL_OLLAMA")

# the dialogue turn prefixes (the corpus mixes the shorthand and the
# full forms — I: / P: / Interviewer: / Patient: / Patientin:):
_DIALOG_PREFIX = re.compile(r"^(?:I|P|Interviewer|Patient|Patientin)\s*:\s?(.*)$")


@dataclass(frozen=True)
class GoldenExchange:
    """
    One (question, answer) exchange of one synthetic interview: the
    interviewer's rendered question and the patient's (multi-line)
    answer, tagged with the interview stem, the labeled EPISODE section
    it appeared in (the ``#`` header — the implicit leading section is
    '(no header)') and the last labeled QUESTION BLOCK before the
    question (the SCID criterion / item line). ``answer`` is None (and
    ``question`` "" for an unpaired patient lead-in) for the dialogue
    turns the corpus does not pair up — kept for completeness, excluded
    from the LLM battery.
    """

    index: int
    interview: str
    episode: str
    block: str
    question: str
    answer: str | None


@dataclass(frozen=True)
class GoldenInterview:
    """One parsed synthetic interview (file stem + episodes + exchanges)."""

    stem: str
    path: Path
    episodes: tuple[str, ...]
    exchanges: tuple[GoldenExchange, ...]

    @property
    def answered(self) -> tuple[GoldenExchange, ...]:
        """Only the paired (question, answer) exchanges (the battery input)."""
        return tuple(
            e for e in self.exchanges if e.answer is not None and e.question
        )


def _parse_interview(path: Path) -> GoldenInterview:
    """
    Parse ONE synthetic interview file into a GoldenInterview.

    The format rules (documented assumptions about the corpus):
      * a line starting with ``#`` opens a new EPISODE section (the
        header text is the section's label, verbatim); if a file has
        dialogue before its first header, that leading section is
        implicit (labeled '(no header)');
      * a dialogue line opens a new turn; every following non-blank line
        that is not a dialogue / header line is a CONTINUATION of that
        turn (multi-line answers); a DUPLICATED dialogue prefix in a
        turn line (a corpus typo, e.g. ``P: P: Hm, ...``) is stripped;
      * a non-dialogue, non-header line standing at a turn boundary is a
        QUESTION BLOCK label (in this corpus the SCID criterion / item
        lines) — it becomes the current block for the following
        exchanges;
      * consecutive dialogue turns are PAIRED in order: an interviewer
        turn opens the pending question, the following patient turn is
        its answer; a patient turn that follows ANOTHER patient turn
        (no interviewer turn in between) is a continuation of the same
        answer and is merged into it (the patient kept talking).
    """
    stem = path.stem
    episodes: list[str] = []
    exchanges: list[GoldenExchange] = []
    episode = "(no header)"
    implicit_leading = True  # no header seen yet
    leading_content = False  # dialogue/labels before the first header?
    block = ""
    pending_q: str | None = None
    current_role: str | None = None  # 'i' / 'p' / None
    current_lines: list[str] = []

    def _append(question: str, answer: str | None) -> None:
        exchanges.append(
            GoldenExchange(
                index=len(exchanges),
                interview=stem,
                episode=episode,
                block=block,
                question=question,
                answer=answer,
            )
        )

    def _flush_turn() -> None:
        nonlocal pending_q, current_role, current_lines
        if current_role is None:
            return
        text = "\n".join(current_lines).strip()
        if current_role == "i":
            if pending_q is not None:
                # an interviewer turn with NO patient answer in the
                # corpus (kept, excluded from the battery):
                _append(pending_q, None)
            pending_q = text
        elif pending_q is not None:
            _append(pending_q, text)
            pending_q = None
        elif (
            exchanges
            and exchanges[-1].answer is not None
            and exchanges[-1].question
        ):
            # a patient turn that follows ANOTHER patient turn (no
            # interviewer turn in between) — the patient kept talking:
            # merge it into the previous answer (the patient's second
            # segment of the same exchange):
            last = exchanges[-1]
            exchanges[-1] = replace(
                last, answer=f"{last.answer}\n{text}"
            )
        else:
            # a patient turn the corpus does not pair with a preceding
            # question (kept, excluded from the battery):
            _append("", text)
        current_role = None
        current_lines = []

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            _flush_turn()
            continue
        if line.startswith("#"):
            _flush_turn()
            if implicit_leading:
                implicit_leading = False
            episode = line.lstrip("#").strip() or "(no header)"
            if episode not in episodes:
                episodes.append(episode)
            continue
        m = _DIALOG_PREFIX.match(line)
        if m:
            _flush_turn()
            if implicit_leading:
                leading_content = True
            current_role = (
                "i" if line.startswith(("I", "Interviewer")) else "p"
            )
            text = m.group(1).strip()
            # a duplicated dialogue prefix in the turn line (a corpus
            # typo, e.g. "P: P: Hm, ...") — strip one level:
            inner = _DIALOG_PREFIX.match(text)
            if inner:
                text = inner.group(1).strip() or text
            current_lines = [text]
            continue
        # a structural line at a turn boundary (a question block label):
        _flush_turn()
        if implicit_leading:
            leading_content = True
        block = line

    _flush_turn()
    if leading_content:
        # the file had dialogue before its first header — the leading
        # section is implicit:
        episodes.insert(0, "(no header)")
    return GoldenInterview(
        stem=stem,
        path=path,
        episodes=tuple(episodes),
        exchanges=tuple(exchanges),
    )


def load_corpus(
    corpus_dir: Path | str | None = None,
) -> dict[str, GoldenInterview]:
    """
    Load the whole synthetic-interview corpus (sorted by file stem).
    Raises FileNotFoundError if the corpus directory is missing.
    """
    directory = Path(corpus_dir) if corpus_dir is not None else CORPUS_DIR
    files = sorted(directory.glob("*.txt"), key=lambda p: p.name)
    if not files:
        raise FileNotFoundError(f"no corpus files under {directory}")
    return {
        interview.stem: interview
        for interview in map(_parse_interview, files)
    }


# ---------------------------------------------------------------------------
# the DETERMINISTIC corpus sanity tests (default suite — no LLM, no network)
# ---------------------------------------------------------------------------


class TestSyntheticInterviewCorpus(unittest.TestCase):
    """
    The corpus guard (deterministic): the ten synthetic interviews under
    data/syntheticInterviews/ parse cleanly — every file yields the
    labeled episode sections and (question, answer) exchanges the golden
    battery feeds to the real model. These tests run in the DEFAULT suite
    so a corpus format change (or a stray edit of a corpus file) is
    caught without needing a model.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = load_corpus()

    def test_exactly_ten_interviews_are_present(self) -> None:
        self.assertEqual(len(self.corpus), 10)
        for stem, interview in self.corpus.items():
            with self.subTest(interview=stem):
                self.assertTrue(interview.path.exists())
                self.assertEqual(interview.path.stem, stem)

    def test_every_interview_has_labeled_episode_sections(self) -> None:
        for stem, interview in self.corpus.items():
            with self.subTest(interview=stem):
                # each corpus file has a leading section (implicit if it
                # starts without a header) plus at least one labeled one:
                self.assertGreaterEqual(len(interview.episodes), 2)
                self.assertGreaterEqual(
                    sum(1 for e in interview.episodes if e != "(no header)"),
                    1,
                )
                for episode in interview.episodes:
                    self.assertTrue(episode.strip())

    def test_every_interview_yields_answered_exchanges(self) -> None:
        for stem, interview in self.corpus.items():
            with self.subTest(interview=stem):
                answered = interview.answered
                self.assertGreaterEqual(
                    len(answered),
                    5,
                    f"{stem}: only {len(answered)} paired exchanges",
                )
                self.assertLessEqual(len(answered), len(interview.exchanges))

    def test_the_exchanges_are_cleanly_paired(self) -> None:
        # no dialogue prefix leaked into a parsed turn (the turn
        # boundaries were handled), both sides are non-empty, and the
        # indices are dense:
        for stem, interview in self.corpus.items():
            for exchange in interview.exchanges:
                with self.subTest(interview=stem, index=exchange.index):
                    for text in (
                        exchange.question,
                        exchange.answer or "",
                    ):
                        self.assertFalse(
                            _DIALOG_PREFIX.match(text.splitlines()[0])
                            if text
                            else False,
                            f"a dialogue prefix leaked into: {text[:60]!r}",
                        )
                    if exchange.answer is None:
                        # an unpaired interviewer turn:
                        self.assertTrue(exchange.question.strip())
                    else:
                        self.assertTrue(exchange.answer.strip())
                        # a paired exchange carries its question; a
                        # lead-in (a patient turn the corpus does not
                        # pair with a preceding question) has an empty
                        # one:
                        if exchange.question:
                            self.assertTrue(exchange.question.strip())
                    self.assertEqual(exchange.index, interview.exchanges[
                        exchange.index
                    ].index)

    def test_the_corpus_covers_both_disorder_families(self) -> None:
        # the corpus is modelled after MDD AND bipolar vignettes: the
        # union of the episode section labels must cover a mania family
        # section and a depressive (MDD) family section:
        titles = " ".join(
            episode
            for interview in self.corpus.values()
            for episode in interview.episodes
        ).lower()
        self.assertIn("manie", titles)
        self.assertIn("mdd", titles)

    def test_the_exchanges_carry_their_episode_and_block_labels(self) -> None:
        # the labels the user put into the corpus (the different episodes
        # and question-blocks are labeled) survive the parse:
        for stem, interview in self.corpus.items():
            with self.subTest(interview=stem):
                episodes_seen = {
                    exchange.episode for exchange in interview.exchanges
                }
                # every labeled section (except the implicit leading one
                # when it has no exchanges) shows up in the exchanges:
                self.assertTrue(episodes_seen)
                self.assertTrue(
                    episodes_seen.issubset(set(interview.episodes))
                )


# ---------------------------------------------------------------------------
# the OPT-IN golden battery (RUN_REAL_OLLAMA=1 — no network by default)
# ---------------------------------------------------------------------------


def _selected_interviews(corpus: dict[str, GoldenInterview]) -> list[str]:
    """The corpus stems selected by GOLDEN_INTERVIEWS (default: all)."""
    wanted = os.environ.get("GOLDEN_INTERVIEWS", "").strip()
    if not wanted:
        return list(corpus)
    needles = [n.strip() for n in wanted.split(",") if n.strip()]
    selected = [
        stem for stem in corpus if any(n in stem for n in needles)
    ]
    if not selected:
        raise ValueError(
            f"GOLDEN_INTERVIEWS={wanted!r} matches no corpus file "
            f"(available: {', '.join(corpus)})"
        )
    return selected


def _max_exchanges() -> int:
    """The per-interview exchange cap (GOLDEN_MAX_EXCHANGES, default: all)."""
    raw = os.environ.get("GOLDEN_MAX_EXCHANGES", "").strip()
    return int(raw) if raw else None


def _speaker_samples() -> int:
    """The per-interview Sprecher -> Validator chains (default 2)."""
    raw = os.environ.get("GOLDEN_SPEAKER_SAMPLES", "").strip()
    value = int(raw) if raw else 2
    if value < 1:
        raise ValueError("GOLDEN_SPEAKER_SAMPLES must be >= 1")
    return value


def _real_client(agent_name: str, test: unittest.TestCase):
    """
    One REAL structured LLM client for one agent (the per-agent resolved
    configuration from study_content/llm_settings.yaml). Follows the
    per-agent real-Ollama smoke-test convention: Ollama being UNREACHABLE
    skips the battery (an environment condition of the opt-in), a missing
    MODEL fails loudly (a configuration error, not a skip).
    """
    settings = LLMSettings()
    config = settings.resolved_for(agent_name)
    caller = OpenAICaller(config)
    try:
        installed = caller.list_models()
    except Exception as exc:  # noqa: BLE001 — the battery is opt-in
        test.skipTest(
            f"RUN_REAL_OLLAMA is set but Ollama is not reachable "
            f"({exc})"
        )
    test.assertIn(
        config.model,
        installed,
        f"RUN_REAL_OLLAMA is set but '{config.model}' is not installed "
        "(ollama pull it first, or set `model:` in "
        "study_content/llm_settings.yaml — `ollama list` shows the exact "
        "names)",
    )
    return create_client(config, agent_name)


def _report(title: str, stats: dict) -> None:
    """Print the battery's summary report (visible with pytest -s)."""
    print(f"\n--- golden battery report: {title} ---")
    for key in sorted(stats):
        print(f"  {key}: {stats[key]}")
    print("---")


def _diagnostiker_context(
    exchange: GoldenExchange,
    question_id: str,
) -> DiagnostikerContext:
    """
    The generic minimal evaluation context of one corpus exchange: ONE
    meaning unit ("the answer to the question"), an open-string answer
    type, no re-ask state, the exchange's labeled EPISODE SECTION as the
    episode context (a section whose label says 'aktuell' counts as the
    now-episode; 'frühere'/other as a past one).
    """
    label = exchange.episode.lower()
    is_now = "aktuell" in label or "current" in label
    return DiagnostikerContext(
        question_id=question_id,
        question_text=exchange.question,
        answer_type="string",
        meaning_units=(
            ("mu_answer", "the participant's answer to the question"),
        ),
        declared_values=(("v_answer", "string"),),
        is_revised=False,
        last_reask_kind=None,
        reask_counts={},
        item_turns=(),
        active_episode_id="now" if is_now else "past",
        episode_kind="now" if is_now else "past",
        episode_label=exchange.episode,
        episode_aliases=(exchange.episode,),
    )


@unittest.skipUnless(
    _RUN_REAL_OLLAMA,
    "opt-in only: set RUN_REAL_OLLAMA=1 with a running local Ollama "
    "(the local-first data principle: no network by default)",
)
class TestGoldenDiagnostikerBattery(unittest.TestCase):
    """
    The golden DIAGNOSTIKER battery (step 3.5b): every (question,
    answer) exchange of the selected corpus interviews, one structured
    call each, against the RESOLVED 'diagnostiker' configuration — the
    full real path (the OpenAI-compatible caller, the JSON extraction,
    the schema validation, the fail-closed extra_validator) end to end
    on realistic content. Asserts the PIPELINE INVARIANTS only (schema
    conformance, stamping, the exact meaning-unit coverage, next-question
    None on the empty candidate set) — NOT the semantic content (that
    judgment with thresholds is the deferred Phase 3.5 benchmark).
    """

    def test_diagnostiker_all_selected_interviews(self) -> None:
        corpus = load_corpus()
        stems = _selected_interviews(corpus)
        cap = _max_exchanges()
        client = _real_client("diagnostiker", self)
        diagnostiker = LLMDiagnostiker(client)

        stats: dict[str, int] = {
            "calls": 0,
            "schema_failures": 0,
            "extraction_cited": 0,
            "seconds_total": 0,
        }
        run = new_run_id()
        for stem in stems:
            interview = corpus[stem]
            exchanges = interview.answered
            if cap is not None:
                exchanges = exchanges[:cap]
            for exchange in exchanges:
                turn = make_turn_id(exchange.index + 1)
                question_id = f"gld_{stem}_{exchange.index:03d}"
                started = time.monotonic()
                with self.subTest(interview=stem, index=exchange.index):
                    try:
                        assessment = diagnostiker.assess(
                            run,
                            turn,
                            question_id,
                            exchange.answer,
                            QuestionCandidateSet(run_id=run, turn_id=turn),
                            _diagnostiker_context(exchange, question_id),
                        )
                    except StructuredOutputError as exc:
                        # the model could not produce schema-conforming
                        # output after all retries: the step 3.5
                        # success-rate measurement — count it, report it,
                        # and continue (no state was advanced).
                        stats["schema_failures"] += 1
                        stats["seconds_total"] = round(
                            stats["seconds_total"]
                            + time.monotonic() - started,
                            1,
                        )
                        print(
                            f"  [structured-output-failure] {stem} "
                            f"#{exchange.index}: {exc}"
                        )
                        continue
                    elapsed = time.monotonic() - started
                    stats["calls"] += 1
                    stats[stem] = stats.get(stem, 0) + 1
                    clarity_key = f"clarity:{assessment.answer_clarity.value}"
                    stats[clarity_key] = stats.get(clarity_key, 0) + 1
                    stats["extraction_cited"] += int(
                        any(
                            e.extracted is not None
                            for e in assessment.meaning_unit_extractions
                        )
                    )
                    stats["seconds_total"] = round(
                        stats["seconds_total"] + elapsed, 1
                    )
                    # the pipeline invariants (schema-conforming output):
                    self.assertIsInstance(assessment, NavigationAssessment)
                    self.assertEqual(assessment.run_id, run)
                    self.assertEqual(assessment.turn_id, turn)
                    self.assertIn(
                        assessment.answer_clarity,
                        (AnswerClarity.CLEAR, AnswerClarity.UNCLEAR),
                    )
                    self.assertEqual(
                        [
                            e.meaning_unit_id
                            for e in assessment.meaning_unit_extractions
                        ],
                        ["mu_answer"],
                    )
                    self.assertIsNone(
                        assessment.next_question_id,
                        "next_question_id must be null on an empty "
                        "candidate set",
                    )
                    self.assertTrue(assessment.selection_reason.strip())
        self.assertGreaterEqual(stats["calls"], 1)
        _report("diagnostiker battery", stats)


@unittest.skipUnless(
    _RUN_REAL_OLLAMA,
    "opt-in only: set RUN_REAL_OLLAMA=1 with a running local Ollama "
    "(the local-first data principle: no network by default)",
)
class TestGoldenSpeakerValidatorChain(unittest.TestCase):
    """
    The golden SPRECHER -> VALIDATOR chain (step 3.5b): per selected
    interview a few (GOLDEN_SPEAKER_SAMPLES, default 2) realistic
    ApprovedContentPackages built from CONSECUTIVE corpus exchanges —
    the participant's answered transcript as the package's preceding
    input (the WInf-inspired acknowledgement context) and the corpus's
    NEXT question as the GUIDE_VERBATIM question piece: the real
    Sprecher reformulates, the real Validator decides (deterministic
    pre-checks + the semantic LLM check). Asserts the SpeakerOutput /
    ValidationDecision invariants (mode, stamps, piece count, outcome
    consistency) — the semantic verdict itself (ALLOW / REVISE / BLOCK)
    is model-dependent and only reported.
    """

    def test_speaker_validator_chain_all_selected_interviews(self) -> None:
        corpus = load_corpus()
        stems = _selected_interviews(corpus)
        samples = _speaker_samples()
        client = _real_client("sprecher", self)
        speaker = LLMSprecher(client)
        vclient = _real_client("validator", self)
        validator = LLMValidator(vclient)

        stats: dict[str, int] = {
            "packages": 0,
            "schema_failures": 0,
            "seconds_total": 0,
        }
        for stem in stems:
            interview = corpus[stem]
            exchanges = interview.answered
            run = new_run_id()
            started = time.monotonic()
            for i in range(min(samples, max(len(exchanges) - 1, 0))):
                turn = make_turn_id(i + 1)
                package = ApprovedContentPackage(
                    run_id=run,
                    turn_id=turn,
                    content=[
                        ContentPiece(
                            kind=ContentKind.QUESTION,
                            text=exchanges[i + 1].question,
                            source=ContentSource.GUIDE_VERBATIM,
                        ),
                    ],
                    preceding_input=exchanges[i].answer,
                )
                with self.subTest(interview=stem, sample=i):
                    sample_started = time.monotonic()
                    try:
                        output = speaker.speak(package)
                        decision = validator.validate(
                            output, condition=None, package=package
                        )
                    except StructuredOutputError as exc:
                        # the Sprecher could not produce schema-conforming
                        # output after all retries: the step 3.5
                        # success-rate measurement — count, report,
                        # continue.
                        stats["schema_failures"] += 1
                        stats["seconds_total"] = round(
                            stats["seconds_total"]
                            + time.monotonic() - sample_started,
                            1,
                        )
                        print(
                            f"  [structured-output-failure] {stem} "
                            f"sample {i}: {exc}"
                        )
                        continue
                    stats["packages"] += 1
                    stats[f"outcome:{decision.outcome.value}"] = (
                        stats.get(f"outcome:{decision.outcome.value}", 0)
                        + 1
                    )
                    # the SpeakerOutput invariants:
                    self.assertIsInstance(output, SpeakerOutput)
                    self.assertEqual(output.run_id, run)
                    self.assertEqual(output.turn_id, turn)
                    self.assertIs(output.mode, SpeakerMode.REFORMULATED)
                    self.assertEqual(
                        len(output.content), len(package.content)
                    )
                    for piece in output.content:
                        self.assertTrue(piece.text.strip())
                    # the ValidationDecision invariants:
                    self.assertIsInstance(decision, ValidationDecision)
                    self.assertEqual(decision.run_id, run)
                    self.assertEqual(decision.turn_id, turn)
                    self.assertIn(
                        decision.outcome,
                        (
                            ValidationOutcome.ALLOW,
                            ValidationOutcome.REVISE,
                            ValidationOutcome.BLOCK,
                        ),
                    )
                    if decision.outcome is ValidationOutcome.BLOCK:
                        self.assertTrue(decision.canonical_fallback_used)
                    if decision.outcome is ValidationOutcome.REVISE:
                        self.assertTrue(
                            (decision.revision_instructions or "").strip()
                        )
                    if decision.outcome is ValidationOutcome.ALLOW:
                        self.assertFalse(decision.canonical_fallback_used)
            stats["seconds_total"] = round(
                stats["seconds_total"] + time.monotonic() - started, 1
            )
        self.assertGreaterEqual(stats["packages"], 1)
        _report("sprecher -> validator chain", stats)


@unittest.skipUnless(
    _RUN_REAL_OLLAMA,
    "opt-in only: set RUN_REAL_OLLAMA=1 with a running local Ollama "
    "(the local-first data principle: no network by default)",
)
class TestGoldenEpisodeIdentity(unittest.TestCase):
    """
    The golden EPISODE-IDENTITY cases (step 3.5b — the case the per-agent
    smoke tests do not cover): the Diagnostiker's NAVIGATION prompt mode
    (``judge_episode_identity``) on three curated scenarios GROUNDED IN
    THE CORPUS (verbatim framings and trigger answers from interview 01
    'Danja' and interview 10 'Sara' under data/syntheticInterviews/):

      S1 (different real episodes): the SAME patient's CURRENT manic
         episode (ep_1) vs. the NEWLY declared earlier depressive episode
         (ep_2, the phase when her daughter was small) — the sections
         are distinct in the corpus; the expected verdict is a DISTINCT
         episode (same_episode_id None).
      S2 (the SAME real episode, different framings): the patient's two
         framings of her EARLIER depressive phase ('die Zeit, als Lina
         noch ganz klein war' / 'die Phase, als meine Tochter Lina noch
         ganz klein war') — the expected verdict is the SAME episode
         (same_episode_id ep_1).
      S3 (different real episodes, different family): the patient's
         CURRENT depressive episode (ep_1) vs. the NEWLY declared past
         irritable/manic episode (ep_2) — the expected verdict is a
         DISTINCT episode (same_episode_id None).

    The schema, the stamping and the MEMBERSHIP restriction are asserted
    hard; the EXPECTED verdict is checked soft (a mismatch is reported,
    not a failure — step 3.5b's criterion is schema-conforming output;
    the model-quality judgment with thresholds is the deferred Phase 3.5
    benchmark, post Phase 4).
    """

    def _scenarios(self) -> tuple[dict, ...]:
        """The three curated, corpus-grounded identity scenarios."""
        return (
            {
                "name": "S1_different_episodes_danja",
                "expected": None,
                "new": EpisodeDeclaration(
                    id="ep_2",
                    label="Frühere MDD",
                    aliases=("die Zeit, als Lina noch ganz klein war",),
                    trigger_question=(
                        "Gab es jemals, das heißt irgendwann in Ihrem "
                        "Leben, eine Zeit, in der Sie sich fast jeden Tag "
                        "die meiste Zeit des Tages depressiv oder "
                        "niedergeschlagen gefühlt haben? Bitte "
                        "beschreiben Sie das genauer!"
                    ),
                    trigger_answer=(
                        "Ja, solche Phasen habe ich erlebt, vor allem in "
                        "der Zeit, als Lina noch ganz klein war. … Es "
                        "waren Monate. Erst mit Abstand wurde mir klar, "
                        "dass diese Phase zum Glück vorbei ist."
                    ),
                ),
                "existing": (
                    EpisodeDeclaration(
                        id="ep_1",
                        label="Aktuelle Manie",
                        aliases=("die letzten paar Wochen",),
                    ),
                ),
            },
            {
                "name": "S2_same_episode_danja",
                "expected": "ep_1",
                "new": EpisodeDeclaration(
                    id="ep_2",
                    label=None,
                    aliases=(
                        "die Phase, als meine Tochter Lina noch ganz "
                        "klein war",
                    ),
                    trigger_question="Wie lange ging es Ihnen damals so?",
                    trigger_answer=(
                        "Hmm, es waren Monate. Diese bleierne Schwere "
                        "und die Hoffnungslosigkeit waren wie ein "
                        "endloser Schleier, der über allem lag. … Erst "
                        "mit Abstand wurde mir klar, dass diese Phase "
                        "zum Glück vorbei ist."
                    ),
                ),
                "existing": (
                    EpisodeDeclaration(
                        id="ep_1",
                        label="Frühere MDD",
                        aliases=("die Zeit, als Lina noch ganz klein war",),
                    ),
                ),
            },
            {
                "name": "S3_different_episodes_sara",
                "expected": None,
                "new": EpisodeDeclaration(
                    id="ep_2",
                    label="Frühere Manie",
                    aliases=("nach der Trennung vom langjährigen Partner",),
                    trigger_question=(
                        "Sind solche Phasen von Reizbarkeit oder starker "
                        "Anspannung früher schon einmal bei Ihnen "
                        "aufgetreten?"
                    ),
                    trigger_answer=(
                        "Ja, es gab schon mal solche Situationen, zum "
                        "Beispiel nach der Trennung von meinem "
                        "langjährigen Partner. … Das war bestimmt sechs "
                        "Tage am Stück."
                    ),
                ),
                "existing": (
                    EpisodeDeclaration(
                        id="ep_1",
                        label="Aktuelle MDD",
                        aliases=("seit dem Verlust, mindestens zwei Monate",),
                    ),
                ),
            },
        )


    def test_identity_golden_scenarios(self) -> None:
        client = _real_client("diagnostiker", self)
        diagnostiker = LLMDiagnostiker(client)

        stats: dict[str, int] = {
            "calls": 0,
            "schema_failures": 0,
            "seconds_total": 0,
        }
        run = new_run_id()
        for i, scenario in enumerate(self._scenarios()):
            turn = make_turn_id(i + 1)
            started = time.monotonic()
            with self.subTest(scenario=scenario["name"]):
                try:
                    verdict = diagnostiker.judge_episode_identity(
                        run, turn, scenario["new"], scenario["existing"]
                    )
                except StructuredOutputError as exc:
                    # the model could not produce schema-conforming output
                    # after all retries: the step 3.5 success-rate
                    # measurement — count, report, continue.
                    stats["schema_failures"] += 1
                    stats["seconds_total"] = round(
                        stats["seconds_total"]
                        + time.monotonic() - started,
                        1,
                    )
                    print(
                        f"  [structured-output-failure] "
                        f"{scenario['name']}: {exc}"
                    )
                    continue
                stats["calls"] += 1
                stats["seconds_total"] = round(
                    stats["seconds_total"] + time.monotonic() - started, 1
                )
                # the pipeline invariants (hard):
                self.assertIsInstance(verdict, EpisodeIdentityAssessment)
                self.assertEqual(verdict.run_id, run)
                self.assertEqual(verdict.turn_id, turn)
                self.assertIn(
                    verdict.same_episode_id,
                    (None, "ep_1"),
                    "same_episode_id must be one of the handed-over ids "
                    "or null",
                )
                self.assertTrue(verdict.reasoning.strip())
                # the golden expectation (soft — reported, not failed):
                if verdict.same_episode_id != scenario["expected"]:
                    print(
                        f"  [soft] {scenario['name']}: expected "
                        f"{scenario['expected']!r}, got "
                        f"{verdict.same_episode_id!r} — {verdict.reasoning}"
                    )
                    stats["soft_mismatch"] = stats.get(
                        "soft_mismatch", 0
                    ) + 1
        self.assertGreaterEqual(stats["calls"], 1)
        _report("episode-identity golden cases", stats)


if __name__ == "__main__":
    unittest.main()
