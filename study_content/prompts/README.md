# prompts/

This folder holds the plain-text behavior instructions given to the
language model, plus `profiles.yaml`, which names each profile and links
it to its instructions file.

Two profiles exist so far:
- `strict_clinical.txt` — for standardized, validated instruments (e.g.
  SCID-style modules) where exact wording matters. The next fixed question
  is attached completely unchanged after the model's feedback.
- `flexible_conversational.txt` — for more exploratory questionnaires,
  with a warmer tone. The model also smoothly rewords the transition into
  the next question (without changing its meaning).

Which profile a given interview guide uses is set by that guide's
`behavior_profile` field (see `study_content/interviews/*.yaml`).

Lines starting with "#" in the .txt files are comments for you and are
stripped out before the text is sent to the model — edit the instructions
below them freely, or copy one of the files to create a new profile (and
add a matching entry to `profiles.yaml`).

## The LLM Diagnostiker instruction file

`diagnostiker_instruction.txt` is NOT a profile: it is the optional
additive instruction file of the new pipeline's LLM Diagnostiker
(RECONSTRUCTION_PLAN.md Phase 3.2, see `study_content/llm_settings.yaml`).
Lines starting with "#" are comments and are stripped; a missing or
comment-only file leaves the built-in behavior unchanged (the shipped
file is comments only). Your file may ADD study-specific instructions —
the built-in instructions (bilingual, `prompt_language` selects en/de)
and the pinned JSON output schema section (appended last, identical in
both languages) are code constants and always apply.

## The LLM Sprecher instruction file

`sprecher_instruction.txt` is NOT a profile: it is the optional
additive instruction file of the new pipeline's LLM Sprecher (the
agent that reformulates every released question, follow-up and
feedback for natural spoken delivery without changing diagnostically
relevant meaning — RECONSTRUCTION_PLAN.md Phase 3.3, see
`study_content/llm_settings.yaml`). Same convention as the
Diagnostiker's file: lines starting with "#" are comments and are
stripped; a missing or comment-only file leaves the built-in behavior
unchanged (the shipped file is comments only). Your file may ADD
study-specific instructions (tone, length, phrasing preferences) —
the built-in instructions (bilingual, `prompt_language` selects en/de,
including the WInf-inspired acknowledgement behavior) and the pinned
JSON output schema section (appended last, identical in both
languages) are code constants and always apply.

## The LLM Validator instruction file

`validator_instruction.txt` is NOT a profile: it is the optional
additive instruction file of the new pipeline's LLM Validator (the
BINDING EXIT CONTROL on the Sprecher's version: nothing reaches the
participant that the Validator has not released — RECONSTRUCTION_PLAN.md
Phase 3.4, see `study_content/llm_settings.yaml`). Same convention as
the other files: lines starting with "#" are comments and are
stripped; a missing or comment-only file leaves the built-in behavior
unchanged (the shipped file is comments only). Your file may ADD
study-specific instructions for the semantic judgment (the
meaning-fidelity invariants and the semantic safety retest — which
drifts matter most, how to phrase the revision instructions) — the
built-in instructions (bilingual, `prompt_language` selects en/de,
including the fail-closed tie-break), the DETERMINISTIC pre-checks
(role claims, assertive diagnostic wording, the transparency leak,
the WInf-inspired acknowledgement checks — enforced by code before
the model is ever called; the model's semantic safety retest is
their second net for the formulations they cannot catch) and the
pinned JSON output schema section (appended last, identical in both
languages) are code constants and always apply.
