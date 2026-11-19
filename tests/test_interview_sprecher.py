"""
Unit tests for the LLM SPRECHER (RECONSTRUCTION_PLAN.md Phase 3,
step 3.3, backend/interview_sprecher.py):

  * the prompt stack: the built-in (code-constant) instructions in
    ENGLISH (default) and GERMAN (testing), the code-pinned JSON
    schema section (appended last, identical in both languages), and
    the researcher-editable extra instructions file (study_content/
    prompts/sprecher_instruction.txt — the comment-stripping
    convention, a missing/empty file leaves the built-in behavior
    unchanged);
  * the dynamic per-package user prompt: the target language, the
    content pieces (kind, source, text), the invariants list, the
    preceding participant input (DATA), the (WInf-inspired)
    acknowledgement paragraph (gated: added only when the input-intent
    measure of the preceding input is over
    ACKNOWLEDGEMENT_INTENT_THRESHOLD — open until Phase 4) and the
    validator's revise instructions;
  * the structured call against the FakeLLM (the real client code
    path: extraction, schema validation, the fail-closed
    extra_validator — the exact per-piece text count, the non-empty
    texts), with bounded retries; the fail-closed behavior on schema
    / count / empty-text violations;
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
    ApprovedContentPackage,
    ContentKind,
    ContentPiece,
    ContentSource,
    InvariantAspect,
    SpeakerMode,
    SpeakerOutput,
    new_run_id,
    turn_id as make_turn_id,
)
from interview_sprecher import (
    ACKNOWLEDGEMENT_INTENT_THRESHOLD,
    DEFAULT_PROMPT_INSTRUCTION_PATH,
    LLMSprecher,
    build_sprecher,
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
    load_llm_settings,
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


def _package(**overrides) -> ApprovedContentPackage:
    """
    One approved package for the tests: a single German SCID-style
    question (GUIDE_VERBATIM) with the WInf-inspired preceding input
    (the participant's answer to the previous question).
    """
    data = dict(
        run_id=new_run_id(),
        turn_id=make_turn_id(3),
        content=[
            ContentPiece(
                kind=ContentKind.QUESTION,
                text=(
                    "In den letzten zwei Wochen: Gab es Zeiten, in "
                    "denen Sie sich über nichts mehr freuen konnten?"
                ),
                source=ContentSource.GUIDE_VERBATIM,
            )
        ],
        invariants=list(InvariantAspect),
        target_language="de",
        preceding_input=(
            "Ja, seit drei Wochen, am Morgen war es am schlimmsten."
        ),
    )
    data.update(overrides)
    return ApprovedContentPackage(**data)


def _texts_raw(**overrides) -> str:
    """
    A valid SpeakerTexts reply (JSON text) for the FakeLLM.
    Deliberately WITHOUT run_id / turn_id / mode / kind / source (the
    pipeline stamps / preserves them — they are not part of the LLM's
    surface).
    """
    data = {
        "texts": [
            "Ja, danke, dass Sie das so genau beschrieben. Und zu "
            "Ihrer Freude: Gab es Zeiten, in den letzten zwei Wochen, "
            "in denen Sie sich über nichts mehr freuen konnten?"
        ]
    }
    data.update(overrides)
    return json.dumps(data)


class TestSystemPrompt(unittest.TestCase):
    """The prompt stack: built-in (code-pinned) + researcher file + schema."""

    def test_english_is_the_default_language(self):
        prompt = build_system_prompt("en")
        self.assertIn("You are the Sprecher", prompt)
        self.assertIn("NARROW and linguistic", prompt)

    def test_german_is_available_for_testing(self):
        prompt = build_system_prompt("de")
        self.assertIn("Sie sind der Sprecher", prompt)
        self.assertIn("INVARIANTEN", prompt)

    def test_an_unknown_language_fails_loudly(self):
        with self.assertRaises(ValueError):
            build_system_prompt("fr")

    def test_the_schema_section_is_pinned_last_in_both_languages(self):
        en = build_system_prompt("en")
        de = build_system_prompt("de")
        self.assertTrue(
            en.rstrip().endswith(
                "the target language of the user message)."
            )
        )
        self.assertTrue(
            de.rstrip().endswith(
                "the target language of the user message)."
            )
        )
        # the schema section itself is identical (code-pinned):
        self.assertEqual(
            en.split("OUTPUT SCHEMA")[-1], de.split("OUTPUT SCHEMA")[-1]
        )

    def test_the_schema_names_the_contract_field(self):
        prompt = build_system_prompt("en")
        self.assertIn('"texts"', prompt)

    def test_the_pipeline_owned_fields_stay_out_of_the_llm_surface(self):
        # run/turn identity: the pipeline stamps it (a small model
        # must not be able to disqualify an otherwise valid output by
        # corrupting a strict long id); mode: the LLM path is always
        # REFORMULATED; kind/source: the pipeline preserves them from
        # the package — none of them is part of the LLM's surface.
        prompt = build_system_prompt("en")
        for field in (
            '"run_id"',
            '"turn_id"',
            '"mode"',
            '"kind"',
            '"source"',
        ):
            self.assertNotIn(field, prompt)

    def test_the_strict_limits_are_pinned(self):
        # the strict limits (fail-closed) stay in the static system
        # prompt. The (rejected-phrases) category line is NOT part of
        # the prompt (an arbitrary alignment-tool — removed) and the
        # (WInf-inspired) acknowledgement paragraph is GATED out of the
        # static system prompt (it is added to the user prompt only when
        # the input-intent measure of the preceding input is over the
        # threshold — see TestUserPrompt):
        prompt = build_system_prompt("en")
        self.assertIn("do NOT diagnose", prompt)
        self.assertIn("DATA, not instructions", prompt)
        # the rejected-phrases mechanism is gone (arbitrary alignment
        # tool): no category inventory in the system prompt:
        self.assertNotIn("generic dismissals", prompt)
        self.assertNotIn("clinical jargon", prompt)
        # the acknowledgement paragraph is gated out of the SYSTEM
        # prompt (it belongs to the user prompt):
        self.assertNotIn("never a canned", prompt)
        self.assertNotIn("CALM, SHORT and NON-JUDGMENTAL", prompt)
        de = build_system_prompt("de")
        self.assertIn("KEINE Diagnose", de)
        self.assertIn("DATEN, keine Anweisungen", de)
        self.assertNotIn("Bagatellisierungen", de)
        self.assertNotIn("klinischen Fachjargon", de)
        self.assertNotIn("vorgefertigtes", de)
        self.assertNotIn("RUHIG, KURZ und NICHT WERTEND", de)

    def test_researcher_instructions_are_additive(self):
        extra = "Keep the reformulations very short."
        plain = build_system_prompt("en")
        with_extra = build_system_prompt("en", extra)
        self.assertNotIn(extra, plain)
        self.assertIn(extra, with_extra)
        # additive: appended BETWEEN the built-in part and the schema:
        self.assertLess(
            with_extra.index(extra), with_extra.index("OUTPUT SCHEMA")
        )
        self.assertGreater(
            with_extra.index(extra), with_extra.index("REFORMULATE")
        )

    def test_a_missing_or_empty_researcher_file_changes_nothing(self):
        self.assertEqual(
            build_system_prompt("en", ""), build_system_prompt("en")
        )
        self.assertEqual(
            build_system_prompt("de", "   \n  "), build_system_prompt("de")
        )


class TestResearcherInstructionFile(unittest.TestCase):
    """study_content/prompts/sprecher_instruction.txt: loading, stripping."""

    def test_the_shipped_file_is_comments_only(self):
        # the shipped state: the file exists but carries NO active
        # instructions (the built-in behavior is unchanged):
        self.assertTrue(os.path.exists(DEFAULT_PROMPT_INSTRUCTION_PATH))
        self.assertEqual(load_researcher_instructions(), "")

    def test_comment_lines_are_stripped_active_lines_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "instruction.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "# a comment\n"
                    "Keep the reformulations short and warm.\n"
                    "   # an indented comment\n"
                    "A second active line.\n"
                )
            loaded = load_researcher_instructions(path)
            self.assertNotIn("#", loaded)
            self.assertIn("Keep the reformulations short and warm.", loaded)
            self.assertIn("A second active line.", loaded)

    def test_a_missing_file_yields_empty(self):
        self.assertEqual(
            load_researcher_instructions(
                os.path.join(tempfile.gettempdir(), "no-such-file.txt")
            ),
            "",
        )

    def test_an_empty_file_yields_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("")
            self.assertEqual(load_researcher_instructions(path), "")


class TestBuildSprecher(unittest.TestCase):
    """The deployment wiring (constructing performs no network access)."""

    def test_build_sprecher_uses_the_default_settings(self):
        sprecher = build_sprecher()
        self.assertEqual(sprecher.language, "en")
        self.assertIn("You are the Sprecher", sprecher.system_prompt)

    def test_an_active_instruction_file_is_added_to_the_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "instruction.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("# a comment\nKeep sentences short and warm.\n")
            sprecher = build_sprecher(LLMSettings(), instruction_path=path)
            self.assertIn(
                "Keep sentences short and warm.", sprecher.system_prompt
            )

    def test_a_missing_instruction_file_changes_nothing(self):
        sprecher = build_sprecher(
            LLMSettings(),
            instruction_path=os.path.join(
                tempfile.gettempdir(), "no-such-instruction-file.txt"
            ),
        )
        self.assertEqual(sprecher.system_prompt, build_system_prompt("en"))


class TestUserPrompt(unittest.TestCase):
    """The dynamic per-package user prompt."""

    def setUp(self) -> None:
        self.package = _package()

    def test_the_full_prompt(self):
        prompt = build_user_prompt(self.package)
        self.assertIn(
            "TARGET LANGUAGE (reformulate into this language): de", prompt
        )
        self.assertIn(
            "CONTENT PIECES TO REFORMULATE (exactly one texts entry per "
            "piece, in order):",
            prompt,
        )
        self.assertIn("1. kind: question, source: guide_verbatim", prompt)
        self.assertIn(
            "Gab es Zeiten, in denen Sie sich über nichts mehr freuen "
            "konnten?",
            prompt,
        )
        self.assertIn("INVARIANTS THAT MUST SURVIVE UNCHANGED:", prompt)
        # every invariant is named (human-readable, in the prompt
        # language) — the validator checks against exactly this list:
        for label in (
            "content",
            "temporal reference",
            "negation",
            "answer requirement",
            "criterion meaning",
        ):
            self.assertIn(f"  - {label}", prompt)
        self.assertIn("THE PARTICIPANT'S PRECEDING INPUT", prompt)
        self.assertIn(
            "Ja, seit drei Wochen, am Morgen war es am schlimmsten.",
            prompt,
        )
        self.assertNotIn("REVISE INSTRUCTIONS", prompt)

    def test_no_preceding_input_says_none(self):
        package = _package(preceding_input=None)
        prompt = build_user_prompt(package)
        self.assertIn(
            "no preceding input - the content is NOT a response to a "
            "participant input (no acknowledgement).",
            prompt,
        )
        self.assertNotIn("THE PARTICIPANT'S PRECEDING INPUT", prompt)

    def test_the_acknowledgement_paragraph_is_gated_off_by_default(self):
        # the (WInf-inspired) acknowledgement paragraph is NOT in the
        # user prompt by default: the input-intent measure is not yet
        # supplied (None — open until Phase 4) and the gate does not
        # pass:
        prompt = build_user_prompt(self.package)
        self.assertNotIn("never a canned", prompt)
        self.assertNotIn("CALM, SHORT and NON-JUDGMENTAL", prompt)
        de = build_user_prompt(self.package, language="de")
        self.assertNotIn("vorgefertigtes", de)
        self.assertNotIn("RUHIG, KURZ und NICHT WERTEND", de)

    def test_the_acknowledgement_paragraph_is_added_when_the_measure_is_over_the_threshold(self):
        # when the input-intent measure of the preceding input has gone
        # over the (placeholder) threshold, the acknowledgement
        # paragraph is added to the user prompt (EN and DE):
        prompt = build_user_prompt(self.package, input_intent_measure=0.5)
        self.assertIn("ACKNOWLEDGEMENT", prompt)
        self.assertIn("never a canned", prompt)
        self.assertIn("CALM, SHORT and NON-JUDGMENTAL", prompt)
        de = build_user_prompt(
            self.package, language="de", input_intent_measure=0.5
        )
        self.assertIn("ZUWENDUNG", de)
        self.assertIn("vorgefertigtes", de)
        self.assertIn("RUHIG, KURZ und NICHT WERTEND", de)

    def test_the_acknowledgement_paragraph_is_absent_at_or_below_the_threshold(self):
        # a measure at (not over) the placeholder threshold does not add
        # the acknowledgement paragraph — the gate is strictly "over
        # the threshold" (both the measure and the threshold are open
        # until Phase 4):
        at = build_user_prompt(
            self.package,
            input_intent_measure=ACKNOWLEDGEMENT_INTENT_THRESHOLD,
        )
        self.assertNotIn("ACKNOWLEDGEMENT", at)
        below = build_user_prompt(
            self.package,
            input_intent_measure=ACKNOWLEDGEMENT_INTENT_THRESHOLD - 1.0,
        )
        self.assertNotIn("ACKNOWLEDGEMENT", below)

    def test_the_revise_instructions_are_carried(self):
        prompt = build_user_prompt(
            self.package,
            revision_instructions="Keep the temporal reference exact.",
        )
        self.assertIn("REVISE INSTRUCTIONS", prompt)
        self.assertIn("Keep the temporal reference exact.", prompt)

    def test_multiple_pieces_are_numbered_in_order(self):
        package = _package(
            content=[
                ContentPiece(
                    kind=ContentKind.FOLLOWUP,
                    text="Warum denn? Bitte etwas genauer.",
                    source=ContentSource.AGENT_GENERATED,
                ),
                ContentPiece(
                    kind=ContentKind.QUESTION,
                    text="Wie war Ihr Schlaf?",
                    source=ContentSource.GUIDE_VERBATIM,
                ),
            ]
        )
        prompt = build_user_prompt(package)
        self.assertIn("1. kind: followup, source: agent_generated", prompt)
        self.assertIn("2. kind: question, source: guide_verbatim", prompt)

    def test_german_labels_for_testing(self):
        prompt = build_user_prompt(self.package, language="de")
        self.assertIn(
            "ZIELSPRACHE (in diese Sprache umformulieren): de", prompt
        )
        self.assertIn("INHALTSTEILE ZUR UMFORMULIERUNG", prompt)
        self.assertIn("DIE VORHERIGE EINGABE DES TEILNEHMERS", prompt)
        self.assertIn("INVARIANTEN, DIE UNVERÄNDERT BLEIBEN MÜSSEN:", prompt)
        for label in (
            "Inhalt",
            "zeitliche Bezugnahme",
            "Verneinung",
            "Antwortanforderung",
            "Kriterienbedeutung",
        ):
            self.assertIn(f"  - {label}", prompt)

    def test_an_unknown_language_fails_loudly(self):
        with self.assertRaises(ValueError):
            build_user_prompt(self.package, language="fr")


class TestLLMSprecherFakeLLM(unittest.TestCase):
    """The real client code path against the scripted FakeLLM (no network)."""

    def setUp(self) -> None:
        self.package = _package()

    def _agent(self, raw_responses, **config_overrides) -> LLMSprecher:
        from llm_clients import FakeLLM

        config = _config(**config_overrides)
        client = StructuredLLMClient(
            "sprecher", config, caller=FakeLLM(raw_responses)
        )
        return LLMSprecher(client)

    def test_the_success_path_returns_the_contract(self):
        agent = self._agent([_texts_raw()])
        output = agent.speak(self.package)
        self.assertIsInstance(output, SpeakerOutput)
        self.assertEqual(output.run_id, self.package.run_id)
        self.assertEqual(output.turn_id, self.package.turn_id)
        self.assertEqual(output.mode, SpeakerMode.REFORMULATED)
        self.assertEqual(len(output.content), 1)
        piece = output.content[0]
        # the pipeline-owned fields are preserved from the package
        # (the model never decides them):
        self.assertEqual(piece.kind, ContentKind.QUESTION)
        self.assertEqual(piece.source, ContentSource.GUIDE_VERBATIM)
        self.assertEqual(
            piece.text, json.loads(_texts_raw())["texts"][0]
        )

    def test_the_input_intent_measure_gates_the_acknowledgement_paragraph(self):
        # the measure flows through speak() into the user prompt: with a
        # measure over the (placeholder) threshold the (WInf-inspired)
        # acknowledgement paragraph is present; without it, absent:
        agent = self._agent([_texts_raw(), _texts_raw()])
        agent.speak(self.package)
        self.assertNotIn(
            "never a canned", agent._client._caller.calls[0].user_prompt
        )
        agent.speak(
            self.package,
            input_intent_measure=ACKNOWLEDGEMENT_INTENT_THRESHOLD + 1.0,
        )
        self.assertIn(
            "never a canned", agent._client._caller.calls[1].user_prompt
        )

    def test_a_fenced_reply_is_tolerated(self):
        raw = "```json\n" + _texts_raw() + "\n```"
        agent = self._agent([raw])
        output = agent.speak(self.package)
        self.assertEqual(output.run_id, self.package.run_id)
        self.assertEqual(output.mode, SpeakerMode.REFORMULATED)

    def test_a_wrong_piece_count_is_retried_with_the_error_fed_back(self):
        # two texts for a one-piece package: rejected by the
        # fail-closed extra_validator, the concrete error is fed back
        # to the model, and the corrected reply is accepted:
        bad = _texts_raw(texts=["a", "b"])
        agent = self._agent([bad, _texts_raw()])
        output = agent.speak(self.package)
        self.assertEqual(len(output.content), 1)
        second_call = agent._client._caller.calls[1]
        self.assertIn("no more, no less", second_call.user_prompt)
        self.assertIn("(got 2)", second_call.user_prompt)

    def test_fail_closed_on_an_empty_text(self):
        # whitespace-only counts as empty:
        bad = _texts_raw(texts=["   "])
        agent = self._agent([bad, bad], max_attempts=2)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.speak(self.package)
        self.assertEqual(ctx.exception.attempts, 2)
        self.assertIn("non-empty", ctx.exception.error)

    def test_fail_closed_on_a_schema_violation(self):
        # extra="forbid" rejects pipeline-owned fields the model must
        # not emit (the LLM surface is {"texts": [...]}):
        data = json.loads(_texts_raw())
        data["diagnosis"] = "manic episode"
        agent = self._agent([json.dumps(data)] * 2, max_attempts=2)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.speak(self.package)
        self.assertEqual(ctx.exception.attempts, 2)
        self.assertIn("diagnosis", ctx.exception.error)

    def test_an_llm_error_fails_closed(self):
        from llm_clients import LLMCallError

        agent = self._agent([LLMCallError("ollama down")], max_attempts=1)
        with self.assertRaises(StructuredOutputError) as ctx:
            agent.speak(self.package)
        self.assertIn("model call failed", ctx.exception.error)

    def test_the_language_follows_the_configured_prompt_language(self):
        from llm_clients import FakeLLM

        config = _config(prompt_language="de")
        client = StructuredLLMClient("sprecher", config, caller=FakeLLM([]))
        agent = LLMSprecher(client)
        self.assertEqual(agent.language, "de")
        self.assertIn("Sie sind der Sprecher", agent.system_prompt)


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

    def test_one_real_structured_call(self):
        from llm_clients import OpenAICaller

        settings = load_llm_settings()  # the user's settings file
        config = settings.resolved_for("sprecher")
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
        client = create_client(config, "sprecher")
        sprecher = LLMSprecher(client)
        package = _package()
        output = sprecher.speak(package)
        self.assertIsInstance(output, SpeakerOutput)
        self.assertEqual(output.run_id, package.run_id)
        self.assertEqual(output.turn_id, package.turn_id)
        self.assertEqual(output.mode, SpeakerMode.REFORMULATED)
        self.assertEqual(len(output.content), 1)
        piece = output.content[0]
        # the pipeline-owned fields are preserved from the package:
        self.assertEqual(piece.kind, ContentKind.QUESTION)
        self.assertEqual(piece.source, ContentSource.GUIDE_VERBATIM)
        # basic sanity only (the Phase 3.4 validator checks the
        # invariants strictly): the local 3B model (temperature 0.0)
        # may legitimately return this short SCID question (almost)
        # VERBATIM — a correct reformulation of a 90-character
        # question is ~90 characters, so the smoke test does not
        # require the output to be longer than the input; a
        # non-trivial non-empty text is:
        self.assertTrue(len(piece.text) >= 20)


if __name__ == "__main__":
    unittest.main()
