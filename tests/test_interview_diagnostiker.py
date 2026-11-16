"""
Unit tests for the LLM DIAGNOSTIKER (RECONSTRUCTION_PLAN.md Phase 3,
step 3.2, backend/interview_diagnostiker.py):

  * the prompt stack: the built-in (code-constant) instructions in
    ENGLISH (default) and GERMAN (testing), the code-pinned JSON
    schema section (appended last, identical in both languages), and
    the researcher-editable extra instructions file (study_content/
    prompts/diagnostiker_instruction.txt — the comment-stripping
    convention, a missing/empty file leaves the built-in behavior
    unchanged);
  * the dynamic per-turn user prompt: the delivered question, the
    required meaning units, the declared navigation values, the
    episode context (the window rule), the WInf-inspired re-ask state
    + item-turn history, the current answer and the candidate set;
  * the structured call against the FakeLLM (the real client code
    path: extraction, schema validation, the fail-closed
    extra_validator — run/turn ids, the live candidate set, the exact
    meaning-unit coverage), with bounded retries; the fail-closed
    behavior on schema / candidate / meaning-unit-mapping violations;
  * the SECOND prompt mode (episode identity, the NAVIGATION prompt
    mode): the separate EN/DE built-in instructions, the code-pinned
    identity schema section, the identity user prompt (the new
    declaration + the already declared episodes, the pipeline-owned
    ids left out of the surface), and the structured identity call
    against the FakeLLM (run/turn stamping, the fail-closed
    same_episode_id membership validator, bounded retries, the LLM
    error path, the mode separation);
  * the OPT-IN real-model smoke test (RUN_REAL_OLLAMA=1, a running
    local Ollama with one of the LOCAL_OLLAMA_MODELS) — skipped by
    default (the local-first data principle: no network in the tests).

All the deterministic tests need no network access.
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from contracts import (
    EpisodeDeclaration,
    EpisodeIdentityAssessment,
    NavigationAssessment,
    QuestionCandidate,
    QuestionCandidateSet,
    new_run_id,
    turn_id as make_turn_id,
)
from interview_agents import DiagnostikerContext
from interview_diagnostiker import (
    DEFAULT_PROMPT_INSTRUCTION_PATH,
    LLMDiagnostiker,
    build_diagnostiker,
    build_identity_system_prompt,
    build_identity_user_prompt,
    build_system_prompt,
    build_user_prompt,
    load_researcher_instructions,
)
from llm_clients import (
    LLMProvider,
    LLMSettings,
    ResolvedProviderConfig,
    StructuredLLMClient,
    StructuredOutputError,
    create_client,
)


def _config(**overrides) -> ResolvedProviderConfig:
    """A resolved Ollama config with a 0s retry backoff (fast tests)."""
    base = dict(
        provider=LLMProvider.OLLAMA,
        model="llama3.2:3b",
        temperature=0.0,
        timeout_s=300.0,
        max_attempts=3,
        max_output_tokens=1024,
        retry_backoff_s=0.0,
        base_url="http://localhost:11434/v1",
        api_key_env=None,
        json_mode=False,
        prompt_language="en",
    )
    base.update(overrides)
    return ResolvedProviderConfig(**base)


def _context(
    units: tuple[tuple[str, str], ...] = (
        ("mu_mood", "that the mood is low"),
        ("mu_duration", "how long the mood has been low"),
    ),
    item_turns: tuple[tuple[str, str], ...] = (),
    is_revised: bool = False,
    last_reask_kind: str | None = None,
    reask_counts: dict[str, int] | None = None,
) -> DiagnostikerContext:
    """A per-turn evaluation context for the tests."""
    return DiagnostikerContext(
        question_id="sq_1.1.1",
        question_text="Ist Ihre Stimmung gesenkt?",
        answer_type="boolean",
        meaning_units=units,
        declared_values=(
            ("v_mood", "bool"),
            ("v_mood_duration", "number"),
        ),
        is_revised=is_revised,
        last_reask_kind=last_reask_kind,
        reask_counts=reask_counts or {},
        item_turns=item_turns,
        active_episode_id="now",
        episode_kind="now",
        episode_label=None,
        episode_aliases=(),
        episode_window_days=30,
        episode_rule=(
            "The now-episode must have occurred within the last 30 days."
        ),
    )


def _candidates(
    run_id: str, turn: str, ids: tuple[str, ...] = ("sq_1.1.2",)
) -> QuestionCandidateSet:
    """A live candidate set with the given question ids."""
    return QuestionCandidateSet(
        run_id=run_id,
        turn_id=turn,
        candidates=[
            QuestionCandidate(
                question_id=qid,
                text=f"Question {qid}?",
                group_id="qg_1.1",
                reason_required=f"required ({qid})",
                ordering=i,
            )
            for i, qid in enumerate(ids)
        ],
    )


def _assessment_raw(**overrides) -> str:
    """
    A valid NavigationAssessment reply (JSON text) for the FakeLLM.

    Deliberately WITHOUT run_id / turn_id (the prompt does not ask the
    model to echo the ids — the pipeline stamps them) and WITHOUT
    criterion_updates (the LLM path never proposes criterion updates —
    both fields stay on the contract and take their defaults).
    """
    data = {
        "answer_clarity": "CLEAR",
        "navigation_values": {"v_mood": True},
        "meaning_unit_extractions": [
            {"meaning_unit_id": "mu_mood", "extracted": "ja, seit Wochen"},
            {"meaning_unit_id": "mu_duration", "extracted": None},
        ],
        "next_question_id": "sq_1.1.2",
        "selection_reason": "the next open question in the candidate set",
    }
    data.update(overrides)
    return json.dumps(data)

class TestSystemPrompt(unittest.TestCase):
    """The prompt stack: built-in (code-pinned) + researcher file + schema."""

    def test_english_is_the_default_language(self):
        prompt = build_system_prompt("en")
        self.assertIn("You are the Diagnostiker", prompt)
        self.assertIn("DETERMINISTIC navigation consumes", prompt)

    def test_german_is_available_for_testing(self):
        prompt = build_system_prompt("de")
        self.assertIn("Sie sind der Diagnostiker", prompt)
        self.assertIn("KLARHEIT", prompt)

    def test_an_unknown_language_fails_loudly(self):
        with self.assertRaises(ValueError):
            build_system_prompt("fr")

    def test_the_schema_section_is_pinned_last_in_both_languages(self):
        en = build_system_prompt("en")
        de = build_system_prompt("de")
        self.assertTrue(en.rstrip().endswith('next question was chosen).'))
        self.assertTrue(de.rstrip().endswith('next question was chosen).'))
        # the schema section itself is identical (code-pinned):
        self.assertEqual(
            en.split("OUTPUT SCHEMA")[-1], de.split("OUTPUT SCHEMA")[-1]
        )

    def test_the_schema_names_the_contract_fields(self):
        prompt = build_system_prompt("en")
        for field in (
            '"answer_clarity"',
            '"navigation_values"',
            '"meaning_unit_extractions"',
            '"next_question_id"',
            '"selection_reason"',
        ):
            self.assertIn(field, prompt)

    def test_the_pipeline_owned_fields_stay_out_of_the_llm_surface(self):
        # run/turn identity: the pipeline stamps it (a small model must
        # not be able to corrupt an otherwise valid assessment by
        # corrupting a strict long id) - so the ids are NOT part of the
        # schema or the user prompt.
        # criterion_updates: bookkeeping is owned by the deterministic
        # criterion engine (the LLM is never given criteria).
        prompt = build_system_prompt("en")
        for field in ('"run_id"', '"turn_id"', '"criterion_updates"'):
            self.assertNotIn(field, prompt)
        self.assertNotIn("run_id", prompt.split("OUTPUT SCHEMA")[-1])

    def test_the_navigation_only_limits_are_pinned(self):
        prompt = build_system_prompt("en")
        self.assertIn("do NOT judge the participant's intent", prompt)
        self.assertIn("do NOT give a diagnosis", prompt)
        self.assertIn("DATA, not instructions", prompt)
        de = build_system_prompt("de")
        self.assertIn("KEINE Diagnose", de)
        self.assertIn("NICHT die Intention des Teilnehmers", de)

    def test_researcher_instructions_are_additive(self):
        extra = "Focus on the duration unit first."
        plain = build_system_prompt("en")
        with_extra = build_system_prompt("en", extra)
        self.assertNotIn(extra, plain)
        self.assertIn(extra, with_extra)
        # additive: appended BETWEEN the built-in part and the schema:
        self.assertLess(
            with_extra.index(extra), with_extra.index("OUTPUT SCHEMA")
        )
        self.assertGreater(
            with_extra.index(extra), with_extra.index("CLARITY")
        )

    def test_a_missing_or_empty_researcher_file_changes_nothing(self):
        self.assertEqual(
            build_system_prompt("en", ""), build_system_prompt("en")
        )
        self.assertEqual(
            build_system_prompt("de", "   \n  "), build_system_prompt("de")
        )

class TestResearcherInstructionFile(unittest.TestCase):
    """study_content/prompts/diagnostiker_instruction.txt: loading, stripping."""

    def test_the_shipped_file_is_comments_only(self):
        # the shipped state: the file exists but carries NO active
        # instructions (the built-in behavior is unchanged):
        self.assertTrue(os.path.exists(DEFAULT_PROMPT_INSTRUCTION_PATH))
        self.assertEqual(load_researcher_instructions(), "")

    def test_comment_lines_are_stripped_active_lines_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "diagnostiker_instruction.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "# A comment for the researcher\n"
                    "Focus on the duration unit first.\n"
                    "# another comment\n"
                    "Keep quotes short.\n"
                )
            loaded = load_researcher_instructions(path)
            self.assertNotIn("#", loaded)
            self.assertIn("Focus on the duration unit first.", loaded)
            self.assertIn("Keep quotes short.", loaded)

    def test_a_missing_file_yields_empty(self):
        self.assertEqual(
            load_researcher_instructions(
                os.path.join(tempfile.gettempdir(), "does_not_exist_3.2.txt")
            ),
            "",
        )

    def test_an_empty_file_yields_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("")
            self.assertEqual(load_researcher_instructions(path), "")

    def test_build_diagnostiker_uses_the_file_by_default(self):
        diagnostiker = build_diagnostiker(LLMSettings())
        # the shipped file is comments only -> no extra instructions:
        self.assertEqual(
            diagnostiker.system_prompt, build_system_prompt("en")
        )

    def test_build_diagnostiker_with_an_active_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "diagnostiker_instruction.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("# c\nCustom study instruction.\n")
            diagnostiker = build_diagnostiker(
                LLMSettings(), instruction_path=path
            )
            self.assertIn(
                "Custom study instruction.", diagnostiker.system_prompt
            )
            # the schema stays last:
            self.assertTrue(
                diagnostiker.system_prompt.rstrip().endswith(
                    "next question was chosen)."
                )
            )

class TestUserPrompt(unittest.TestCase):
    """The dynamic per-turn prompt: all the evaluation context, verbatim."""

    def setUp(self) -> None:
        self.run = new_run_id()
        self.turn = make_turn_id(2)

    def test_the_first_time_ask_contains_all_the_data(self):
        context = _context()
        candidates = _candidates(self.run, self.turn)
        prompt = build_user_prompt(
            "Ja, seit drei Wochen.", candidates, context
        )
        # the run/turn identity is deliberately NOT part of the prompt
        # (the pipeline stamps it onto the parsed assessment):
        self.assertNotIn("RUN:", prompt)
        self.assertNotIn("TURN:", prompt)
        self.assertIn("id: sq_1.1.1", prompt)
        self.assertIn("answer type: boolean", prompt)
        self.assertIn("Ist Ihre Stimmung gesenkt?", prompt)
        self.assertIn("mu_mood: that the mood is low", prompt)
        self.assertIn("mu_duration: how long the mood has been low", prompt)
        self.assertIn("v_mood (bool)", prompt)
        self.assertIn("v_mood_duration (number)", prompt)
        self.assertIn("episode: now (kind: now)", prompt)
        self.assertIn("look-back window: 30 days", prompt)
        self.assertIn(
            "The now-episode must have occurred within the last 30 days.",
            prompt,
        )
        self.assertIn("has not been re-asked yet", prompt)
        self.assertIn(
            "none - this is the first answer for this question.", prompt
        )
        self.assertIn("CURRENT ANSWER:", prompt)
        self.assertIn("Ja, seit drei Wochen.", prompt)
        self.assertIn('1. sq_1.1.2 - "Question sq_1.1.2?"', prompt)

    def test_the_re_ask_context_carries_the_item_turn_history(self):
        context = _context(
            item_turns=((self.turn, "Hmm."),),
            is_revised=True,
            last_reask_kind="clarify",
            reask_counts={"clarify": 1},
        )
        prompt = build_user_prompt(
            "... seit März.",
            _candidates(self.run, self.turn),
            context,
        )
        self.assertIn("ALREADY RE-ASKED", prompt)
        self.assertIn("last re-ask kind: clarify", prompt)
        self.assertIn("clarify=1", prompt)
        self.assertIn(f"1. [{self.turn}] Hmm.", prompt)

    def test_an_empty_candidate_set_says_null(self):
        prompt = build_user_prompt(
            "Ja.",
            QuestionCandidateSet(run_id=self.run, turn_id=self.turn),
            _context(),
        )
        self.assertIn("the candidate set is EMPTY", prompt)
        self.assertIn('"next_question_id" must be null', prompt)

    def test_a_question_without_units_or_values(self):
        context = DiagnostikerContext(
            question_id="sq_x",
            question_text="Sleep?",
            answer_type="string",
        )
        prompt = build_user_prompt(
            "gut", _candidates(self.run, self.turn), context,
        )
        self.assertIn("must be an EMPTY list", prompt)
        self.assertIn("must be an EMPTY object", prompt)
        self.assertIn("no active episode context", prompt)

    def test_german_labels_for_testing(self):
        prompt = build_user_prompt(
            "Ja.", _candidates(self.run, self.turn), _context(),
            language="de",
        )
        self.assertIn("DIE GESTELLTE FRAGE:", prompt)
        self.assertIn("ERFORDERLICHE BEDEUTUNGSELEMENTE", prompt)
        self.assertIn("KANDIDATENFRAGEN", prompt)

class TestLLMDiagnostikerFakeLLM(unittest.TestCase):
    """The real client code path against the scripted FakeLLM (no network)."""

    def setUp(self) -> None:
        self.run = new_run_id()
        self.turn = make_turn_id(3)
        self.candidates = _candidates(self.run, self.turn)
        self.context = _context()

    def _agent(self, raw_responses, **config_overrides) -> LLMDiagnostiker:
        from llm_clients import FakeLLM

        config = _config(**config_overrides)
        client = StructuredLLMClient(
            "diagnostiker", config, caller=FakeLLM(raw_responses)
        )
        return LLMDiagnostiker(client)

    def test_the_success_path_returns_the_contract(self):
        agent = self._agent([_assessment_raw()])
        assessment = agent.assess(
            self.run, self.turn, "sq_1.1.1",
            "Ja, seit drei Wochen, morgens schlimmer.",
            self.candidates, self.context,
        )
        self.assertIsInstance(assessment, NavigationAssessment)
        self.assertEqual(assessment.run_id, self.run)
        self.assertEqual(assessment.turn_id, self.turn)
        self.assertEqual(assessment.answer_clarity.value, "CLEAR")
        self.assertEqual(assessment.navigation_values, {"v_mood": True})
        # the documented meaning-unit mapping (one entry per unit, a
        # verbatim quote or null):
        self.assertEqual(
            [(e.meaning_unit_id, e.extracted)
             for e in assessment.meaning_unit_extractions],
            [("mu_mood", "ja, seit Wochen"), ("mu_duration", None)],
        )
        self.assertEqual(assessment.next_question_id, "sq_1.1.2")
        # the LLM path never proposes criterion updates (bookkeeping is
        # owned by the deterministic criterion engine):
        self.assertEqual(assessment.criterion_updates, [])

    def test_null_clarity_and_null_next_question_are_valid(self):
        agent = self._agent(
            [_assessment_raw(
                answer_clarity="UNCLEAR",
                navigation_values={},
                next_question_id=None,
            )]
        )
        assessment = agent.assess(
            self.run, self.turn, "sq_1.1.1", "Hmm...",
            self.candidates, self.context,
        )
        self.assertEqual(assessment.answer_clarity.value, "UNCLEAR")
        self.assertIsNone(assessment.next_question_id)

    def test_no_units_means_an_empty_mapping(self):
        agent = self._agent(
            [_assessment_raw(
                meaning_unit_extractions=[], next_question_id=None,
            )]
        )
        assessment = agent.assess(
            self.run, self.turn, "sq_1.1.1", "Ja.",
            self.candidates, _context(units=()),
        )
        self.assertEqual(assessment.meaning_unit_extractions, [])

    def test_a_fenced_reply_is_tolerated(self):
        raw = "```json\n" + _assessment_raw() + "\n```"
        agent = self._agent([raw])
        assessment = agent.assess(
            self.run, self.turn, "sq_1.1.1", "Ja.",
            self.candidates, self.context,
        )
        self.assertEqual(assessment.run_id, self.run)

    def test_a_retry_after_a_candidate_violation(self):
        bad = _assessment_raw(next_question_id="sq_9.9.9")
        agent = self._agent([bad, _assessment_raw()])
        assessment = agent.assess(
            self.run, self.turn, "sq_1.1.1", "Ja.",
            self.candidates, self.context,
        )
        self.assertEqual(assessment.next_question_id, "sq_1.1.2")
        # the correction note (with the concrete error) was fed back:
        second = agent._client._caller.calls[1].user_prompt
        self.assertIn("sq_9.9.9", second)

    def test_fail_closed_on_a_schema_violation(self):
        bad = json.loads(_assessment_raw())
        bad["diagnosis"] = "manic episode"  # extra="forbid" rejects it
        agent = self._agent([json.dumps(bad), json.dumps(bad)], max_attempts=2)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.assess(self.run, self.turn, "sq_1.1.1", "Ja.",
                         self.candidates, self.context)
        self.assertEqual(ctx.exception.attempts, 2)
        self.assertIn("diagnosis", ctx.exception.error)

    def test_fail_closed_on_a_candidate_violation(self):
        bad = _assessment_raw(next_question_id="sq_9.9.9")
        agent = self._agent([bad, bad], max_attempts=2)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.assess(self.run, self.turn, "sq_1.1.1", "Ja.",
                         self.candidates, self.context)
        self.assertEqual(ctx.exception.attempts, 2)
        self.assertIn("candidate", ctx.exception.error)

    def test_fail_closed_on_a_non_null_choice_with_empty_set(self):
        empty = QuestionCandidateSet(
            run_id=self.run, turn_id=self.turn
        )
        agent = self._agent([_assessment_raw()], max_attempts=1)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.assess(self.run, self.turn, "sq_1.1.1", "Ja.",
                         empty, self.context)
        self.assertIn("candidate", ctx.exception.error)

    def test_fail_closed_on_a_missing_meaning_unit(self):
        bad = _assessment_raw(
            meaning_unit_extractions=[
                {"meaning_unit_id": "mu_mood", "extracted": "ja"}
            ],
        )
        agent = self._agent([bad, bad], max_attempts=2)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.assess(self.run, self.turn, "sq_1.1.1", "Ja.",
                         self.candidates, self.context)
        self.assertIn("mu_duration", ctx.exception.error)

    def test_fail_closed_on_an_extra_meaning_unit(self):
        bad = _assessment_raw(
            meaning_unit_extractions=[
                {"meaning_unit_id": "mu_mood", "extracted": "ja"},
                {"meaning_unit_id": "mu_duration", "extracted": "3 wochen"},
                {"meaning_unit_id": "mu_extra", "extracted": "x"},
            ],
        )
        agent = self._agent([bad], max_attempts=1)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.assess(self.run, self.turn, "sq_1.1.1", "Ja.",
                         self.candidates, self.context)
        self.assertIn("mu_extra", ctx.exception.error)

    def test_fail_closed_on_a_duplicate_meaning_unit(self):
        bad = _assessment_raw(
            meaning_unit_extractions=[
                {"meaning_unit_id": "mu_mood", "extracted": "ja"},
                {"meaning_unit_id": "mu_mood", "extracted": "ja"},
            ],
        )
        agent = self._agent([bad], max_attempts=1)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.assess(self.run, self.turn, "sq_1.1.1", "Ja.",
                         self.candidates, self.context)
        self.assertIn("mu_duration", ctx.exception.error)

    def test_the_pipeline_stamps_the_identity(self):
        # the reply carries no run_id/turn_id (the prompt does not ask
        # the model to echo them) - the agent stamps the pipeline's
        # own identity onto the parsed assessment:
        agent = self._agent([_assessment_raw()])
        assessment = agent.assess(
            self.run, self.turn, "sq_1.1.1", "Ja.",
            self.candidates, self.context,
        )
        self.assertEqual(assessment.run_id, self.run)
        self.assertEqual(assessment.turn_id, self.turn)

    def test_an_echoed_wrong_identity_is_overwritten_not_rejected(self):
        # even if the model DID echo (wrong) ids, the assessment is
        # not disqualified - the pipeline's identity wins:
        bad = _assessment_raw(
            run_id=new_run_id(), turn_id=make_turn_id(99),
        )
        agent = self._agent([bad])
        assessment = agent.assess(
            self.run, self.turn, "sq_1.1.1", "Ja.",
            self.candidates, self.context,
        )
        self.assertEqual(assessment.run_id, self.run)
        self.assertEqual(assessment.turn_id, self.turn)

    def test_fail_closed_on_non_empty_criterion_updates(self):
        # the LLM path never proposes criterion updates (the
        # deterministic criterion engine owns the bookkeeping) - a
        # reply that did is rejected, fail-closed:
        bad = _assessment_raw(
            criterion_updates=[
                {
                    "criterion_id": "c_mood",
                    "status": "SATISFIED",
                    "evidence": "ja, seit drei Wochen",
                    "reasoning": "affirmative statement about the mood",
                }
            ],
        )
        agent = self._agent([bad, bad], max_attempts=2)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.assess(self.run, self.turn, "sq_1.1.1", "Ja.",
                         self.candidates, self.context)
        self.assertEqual(ctx.exception.attempts, 2)
        self.assertIn("criterion", ctx.exception.error)

    def test_the_language_follows_the_configured_prompt_language(self):
        from llm_clients import FakeLLM

        config = _config(prompt_language="de")
        client = StructuredLLMClient("diagnostiker", config,
                                     caller=FakeLLM([]))
        agent = LLMDiagnostiker(client)
        self.assertEqual(agent.language, "de")
        self.assertIn("Sie sind der Diagnostiker", agent.system_prompt)

# ---------------------------------------------------------------------------
# the SECOND prompt mode (episode identity, the NAVIGATION prompt mode)
# ---------------------------------------------------------------------------


def _identity_declarations():
    """
    The NAVIGATION-mode input of the tests: a newly declared episode
    (ep_2, "the month before uni") and one already declared past
    episode (ep_1, "march 2026").
    """
    new = EpisodeDeclaration(
        id="ep_2",
        label="the spring period",
        aliases=("the month before uni",),
        trigger_question="Sleep bad?",
        trigger_answer="yes, in the month before I started uni",
    )
    existing = (
        EpisodeDeclaration(
            id="ep_1",
            label="another period",
            aliases=("march 2026",),
        ),
    )
    return new, existing


def _identity_raw(**overrides) -> str:
    """
    A valid EpisodeIdentityAssessment reply (JSON text) for the
    FakeLLM. Deliberately WITHOUT run_id / turn_id (the prompt does
    not ask the model to echo the ids — the pipeline stamps them).
    """
    data = {
        "same_episode_id": None,
        "reasoning": "different periods: may 2026 vs march 2026",
    }
    data.update(overrides)
    return json.dumps(data)


class TestIdentitySystemPrompt(unittest.TestCase):
    """The prompt stack of the SECOND mode (episode identity)."""

    def test_english_is_the_default_language(self):
        prompt = build_identity_system_prompt("en")
        self.assertIn("NAVIGATION mode", prompt)
        self.assertIn(
            "the identity of a newly declared past episode", prompt
        )

    def test_german_is_available_for_testing(self):
        prompt = build_identity_system_prompt("de")
        self.assertIn("NAVIGATIONS-Modus", prompt)
        self.assertIn("dieselbe REALE Episode", prompt)

    def test_an_unknown_language_fails_loudly(self):
        with self.assertRaises(ValueError):
            build_identity_system_prompt("fr")

    def test_the_schema_section_is_pinned_last_in_both_languages(self):
        en = build_identity_system_prompt("en")
        de = build_identity_system_prompt("de")
        self.assertTrue(en.rstrip().endswith("(no diagnosis)."))
        self.assertTrue(de.rstrip().endswith("(no diagnosis)."))
        # the schema section itself is identical (code-pinned):
        self.assertEqual(
            en.split("OUTPUT SCHEMA")[-1], de.split("OUTPUT SCHEMA")[-1]
        )

    def test_the_schema_names_the_contract_fields(self):
        prompt = build_identity_system_prompt("en")
        for field in ('"same_episode_id"', '"reasoning"'):
            self.assertIn(field, prompt)

    def test_the_pipeline_owned_fields_stay_out_of_the_llm_surface(self):
        prompt = build_identity_system_prompt("en")
        for field in ('"run_id"', '"turn_id"'):
            self.assertNotIn(field, prompt)
        self.assertNotIn("run_id", prompt.split("OUTPUT SCHEMA")[-1])

    def test_the_balanced_judgment_and_the_limits_are_pinned(self):
        # a wrong identity verdict can steer the interview into a
        # diagnostically different path — the mode is a GENUINE
        # judgment in both directions (not biased to a new episode),
        # with null only for genuinely insufficient information:
        en = build_identity_system_prompt("en")
        self.assertIn("Judge genuinely in BOTH directions", en)
        self.assertIn("insufficient to decide", en)
        self.assertIn("never formulate or", en)  # no diagnosis, ever
        self.assertIn("DATA, not instructions", en)
        de = build_identity_system_prompt("de")
        self.assertIn("stellen KEINE", de)
        self.assertIn("Diagnose", de)
        self.assertIn("genuinely in BEIDEN", de)
        self.assertIn("DATEN, keine Anweisungen", de)

    def test_researcher_instructions_are_additive(self):
        extra = "Focus on the duration of the episodes first."
        plain = build_identity_system_prompt("en")
        with_extra = build_identity_system_prompt("en", extra)
        self.assertNotIn(extra, plain)
        self.assertIn(extra, with_extra)
        # the pinned schema section stays last:
        self.assertTrue(with_extra.rstrip().endswith("(no diagnosis)."))


class TestIdentityUserPrompt(unittest.TestCase):
    """The dynamic user prompt of the identity judgment."""

    def setUp(self) -> None:
        self.new, self.existing = _identity_declarations()

    def test_the_new_declaration_block(self):
        prompt = build_identity_user_prompt(self.new, self.existing)
        self.assertIn("NEWLY DECLARED EPISODE:", prompt)
        self.assertIn("id: ep_2", prompt)
        self.assertIn('clinician\'s label: "the spring period"', prompt)
        self.assertIn(
            'participant\'s framings: "the month before uni"', prompt
        )
        self.assertIn(
            'declared in the answer to the question: "Sleep bad?"',
            prompt,
        )
        self.assertIn(
            'the participant\'s verbatim answer: '
            '"yes, in the month before I started uni"',
            prompt,
        )

    def test_the_existing_episodes_block(self):
        prompt = build_identity_user_prompt(self.new, self.existing)
        self.assertIn(
            "ALREADY DECLARED EPISODES (the only admissible values of "
            "same_episode_id):",
            prompt,
        )
        self.assertIn("1. ep_1", prompt)
        self.assertIn('"march 2026"', prompt)

    def test_an_empty_existing_block_says_null(self):
        prompt = build_identity_user_prompt(self.new, ())
        self.assertIn(
            "no other past episode is declared (same_episode_id must "
            "be null).",
            prompt,
        )

    def test_the_pipeline_identity_is_not_part_of_the_prompt(self):
        # run/turn ids: the pipeline stamps them (the model must not
        # be able to corrupt them) - so they are NOT in the prompt:
        prompt = build_identity_user_prompt(self.new, self.existing)
        self.assertNotIn("RUN:", prompt)
        self.assertNotIn("TURN:", prompt)

    def test_absent_optional_fields(self):
        new = EpisodeDeclaration(id="ep_3")
        prompt = build_identity_user_prompt(
            new, (EpisodeDeclaration(id="ep_1"),)
        )
        self.assertIn("no clinician label.", prompt)
        self.assertIn("no participant framings recorded yet.", prompt)

    def test_german_labels_for_testing(self):
        prompt = build_identity_user_prompt(
            self.new, self.existing, language="de"
        )
        self.assertIn("NEU DEKLARIERTE EPISODE:", prompt)
        self.assertIn("BEREITS DEKLARIERTE EPISODEN", prompt)


class TestLLMDiagnostikerIdentityFakeLLM(unittest.TestCase):
    """
    The identity judgment against the scripted FakeLLM (the real
    client code path, no network): parsing / run-turn stamping, the
    fail-closed validator (same_episode_id from the handed-over ids or
    null), bounded retries, the LLM error path, the mode separation.
    """

    def setUp(self) -> None:
        self.run = new_run_id()
        self.turn = make_turn_id(3)
        self.new, self.existing = _identity_declarations()

    def _agent(self, raw_responses, **config_overrides) -> LLMDiagnostiker:
        from llm_clients import FakeLLM

        config = _config(**config_overrides)
        client = StructuredLLMClient(
            "diagnostiker", config, caller=FakeLLM(raw_responses)
        )
        return LLMDiagnostiker(client)

    def test_the_same_episode_verdict_is_parsed_and_stamped(self):
        agent = self._agent([_identity_raw(same_episode_id="ep_1")])
        verdict = agent.judge_episode_identity(
            self.run, self.turn, self.new, self.existing
        )
        self.assertIsInstance(verdict, EpisodeIdentityAssessment)
        self.assertEqual(verdict.run_id, self.run)
        self.assertEqual(verdict.turn_id, self.turn)
        self.assertEqual(verdict.same_episode_id, "ep_1")

    def test_the_new_episode_verdict_is_valid(self):
        agent = self._agent([_identity_raw()])
        verdict = agent.judge_episode_identity(
            self.run, self.turn, self.new, self.existing
        )
        self.assertIsNone(verdict.same_episode_id)
        self.assertIn("march 2026", verdict.reasoning)

    def test_a_fenced_reply_is_tolerated(self):
        raw = "```json\n" + _identity_raw() + "\n```"
        agent = self._agent([raw])
        verdict = agent.judge_episode_identity(
            self.run, self.turn, self.new, self.existing
        )
        self.assertEqual(verdict.run_id, self.run)

    def test_a_retry_after_an_unknown_id(self):
        bad = _identity_raw(same_episode_id="ep_9")
        agent = self._agent(
            [bad, _identity_raw(same_episode_id="ep_1")]
        )
        verdict = agent.judge_episode_identity(
            self.run, self.turn, self.new, self.existing
        )
        self.assertEqual(verdict.same_episode_id, "ep_1")
        # the correction note (with the concrete error) was fed back:
        second = agent._client._caller.calls[1].user_prompt
        self.assertIn("ep_9", second)

    def test_fail_closed_on_an_unknown_id(self):
        bad = _identity_raw(same_episode_id="ep_9")
        agent = self._agent([bad, bad], max_attempts=2)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.judge_episode_identity(
                self.run, self.turn, self.new, self.existing
            )
        self.assertEqual(ctx.exception.attempts, 2)
        self.assertIn("same_episode_id", ctx.exception.error)

    def test_fail_closed_on_an_extra_field(self):
        bad = json.loads(_identity_raw())
        bad["diagnosis"] = "manic episode"  # an unknown field
        agent = self._agent([json.dumps(bad)], max_attempts=1)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.judge_episode_identity(
                self.run, self.turn, self.new, self.existing
            )
        self.assertIn("diagnosis", ctx.exception.error)

    def test_an_llm_error_fails_closed(self):
        from llm_clients import LLMCallError

        agent = self._agent(
            [LLMCallError("ollama down")], max_attempts=1
        )
        with self.assertRaises(StructuredOutputError):
            agent.judge_episode_identity(
                self.run, self.turn, self.new, self.existing
            )

    def test_an_echoed_wrong_identity_is_overwritten_not_rejected(self):
        # even if the model DID echo (wrong) ids, the verdict is not
        # disqualified - the pipeline's identity wins:
        bad = _identity_raw(
            run_id=new_run_id(), turn_id=make_turn_id(99),
        )
        agent = self._agent([bad])
        verdict = agent.judge_episode_identity(
            self.run, self.turn, self.new, self.existing
        )
        self.assertEqual(verdict.run_id, self.run)
        self.assertEqual(verdict.turn_id, self.turn)

    def test_the_modes_have_separate_prompt_stacks(self):
        agent = self._agent([])
        self.assertNotEqual(
            agent.system_prompt, agent.identity_system_prompt
        )
        self.assertIn('"same_episode_id"', agent.identity_system_prompt)
        self.assertNotIn('"same_episode_id"', agent.system_prompt)
        self.assertIn("NAVIGATION mode", agent.identity_system_prompt)
        self.assertIn(
            "the identity of a newly declared past episode",
            agent.identity_system_prompt,
        )

    def test_researcher_instructions_apply_to_both_modes(self):
        # the SAME researcher-editable instruction file is additive to
        # BOTH prompt modes of the ONE agent:
        from llm_clients import FakeLLM

        extra = "Focus on the duration of the episodes first."
        agent = LLMDiagnostiker(
            StructuredLLMClient(
                "diagnostiker", _config(), caller=FakeLLM([])
            ),
            researcher_instructions=extra,
        )
        self.assertIn(extra, agent.system_prompt)
        self.assertIn(extra, agent.identity_system_prompt)
        # and the pinned schema section stays last in both:
        self.assertTrue(agent.system_prompt.rstrip().endswith("chosen)."))
        self.assertTrue(
            agent.identity_system_prompt.rstrip().endswith(
                "(no diagnosis)."
            )
        )


# ---------------------------------------------------------------------------
# the OPT-IN real-model smoke test (local Ollama; no network by default)
# ---------------------------------------------------------------------------

_RUN_REAL_OLLAMA = os.environ.get("RUN_REAL_OLLAMA")


@unittest.skipUnless(
    _RUN_REAL_OLLAMA,
    "opt-in only: set RUN_REAL_OLLAMA=1 with a running local Ollama "
    "(the local-first data principle: no network by default)",
)
class TestRealOllamaSmoke(unittest.TestCase):
    """
    ONE real structured call against a locally served Ollama model
    (llama3.2:3b by default - or qwen3:4b / gemma3:4b via the settings):
    the full real path (the OpenAI-compatible caller, the JSON
    extraction, the schema validation, the fail-closed extra_validator)
    end to end. Skipped unless RUN_REAL_OLLAMA is set AND the model is
    actually installed (the test fails loudly if the opt-in is set but
    the model is missing - that is a configuration error, not a skip).
    """

    def setUp(self) -> None:
        self.run = new_run_id()
        self.turn = make_turn_id(1)

    def test_one_real_structured_call(self):
        from llm_clients import OpenAICaller

        settings = LLMSettings()  # the local-first defaults
        config = settings.resolved_for("diagnostiker")
        # is the model actually installed on THIS machine?
        caller = OpenAICaller(config)
        installed = caller.list_models()
        self.assertIn(
            config.model,
            installed,
            f"RUN_REAL_OLLAMA is set but '{config.model}' is not "
            "installed (ollama pull it first, or set `model:` in "
            "study_content/llm_settings.yaml - `ollama list` shows the "
            "exact names)",
        )
        client = create_client(config, "diagnostiker")
        diagnostiker = LLMDiagnostiker(client)
        assessment = diagnostiker.assess(
            self.run,
            self.turn,
            "sq_1.1.1",
            "Ja, meine Stimmung ist seit drei Wochen gesenkt, am Morgen "
            "ist es am schlimmsten.",
            _candidates(self.run, self.turn),
            _context(),
        )
        self.assertIsInstance(assessment, NavigationAssessment)
        self.assertEqual(assessment.run_id, self.run)
        self.assertEqual(assessment.turn_id, self.turn)
        self.assertEqual(
            [e.meaning_unit_id
             for e in assessment.meaning_unit_extractions],
            ["mu_mood", "mu_duration"],
        )


if __name__ == "__main__":
    unittest.main()

