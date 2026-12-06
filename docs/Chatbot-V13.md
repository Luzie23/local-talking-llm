# Chatbot V13 — DIAMOND Wording and Routing

6 December 2026 · German DIAMOND-G 1.5.02 mood interview · Based on the audited Downloads/V11 copy

## V13.1 episode framing and answer checks

The optional printed page 46 last-month question now appears in the earlier-episode section only when the corresponding current checklist question has no confirmed answer. When it appears, the chatbot explicitly switches to the last month and delivers the original question verbatim. The earlier-episode item 2 decision still runs using the earlier symptom answers. The current answer is never copied into that decision. The heading rule applies to explicit current-period questions across the mood guide, and earlier-episode evidence is left out of the model context when the question switches to the last month.

The live depression walkthrough exposed two distinct problems. A description with approximate timing and duration was accepted as an answer to a start-and-end question. A date range was then accepted as a comparison with the participant’s usual state. Date questions now check for both temporal bounds or a start with an indication that the episode is ongoing. The comparison questions flag date-only replies. In either case the participant gets a short clarification and the original question is repeated. If the needed evidence remains missing, the outcome stays unresolved. These checks cover focused mania and depression questions and handle common German phrases. Other free-text judgments still depend on model interpretation.

Local verification passed 229 selected tests and 19 subtests. The PDF comparison still found all 131 source text occurrences across 91 clinical item IDs and the 23 numbered decision tables. Four targeted Gemma runs through Flask reproduced the problematic answers on the corresponding mania and depression items. They kept the question active and then advanced after a relevant answer. A complete Gemma replay of the depression interview closed after 39 turns. The duplicate last-month question was omitted and the earlier symptom-count decision still recorded the negative path in this case. This is a local V13.1 update.

## Wording and conversation

The PDF comparison found 131 matching text occurrences across 91 clinical item IDs, including 36 probe occurrences and four source introductions. The verifier also matched the cells of all 23 numbered clinician decision tables. It checks the PDF fingerprint, printed page, wording and punctuation after line-wrap whitespace is normalized. The printed wording at p. 37, including the apparent “Mussten Hat” typo, is reproduced as written. V13 corrects four probe-spacing differences and adds the conditional p. 45 question, both p. 46 last-month passages, and a past-path occurrence of the p. 45 count question.

The guide validates clinical questions, introductions and probes against the register at startup. The model assesses input and may select an approved probe. The clinical prompt is built from registered text. Study feedback, safety and consent copy, episode labels and two past-episode controls are project text. JSON text replies expose question and feedback pieces so a transcript can distinguish the clinical wording from the surrounding message. Full visible replies include both types of text.

A free-text answer that the model classifies as yes or no on a branch screen requires a direct confirmation. An earlier-only timeline followed by a bare affirmative on a last-month screen remains unresolved. The pattern check covers observed German phrasings. Skips, unknowns and explicit negatives are recorded separately. A request to explain the question can get one literal repeat before the item is recorded as unresolved. The system can acknowledge common signs of distress, bereavement or embarrassment without adding clinical detail.

## Routing

V13 pairs lifetime and last-month screens as printed and moves the depression episode count before the symptom questions, once per interview. The V13 clinician console presents the printed decision tables, takes separate current and past judgments, executes the selected episode routes, and records the relevant outcome boxes and disorder-module hierarchy. It asks for a clinician’s confirmation before displaying the p. 45 persistent-depression comparison.

In unattended mode the configured project gates and data-collection paths are still active. Printed decisions that require adjudication are marked pending. One conservative exception advances past the depressive symptom threshold if five of the seven ancillary groups have clear standalone negative answers. That leaves at most four possible symptoms even if both core symptoms were present. Positive symptom counts, external module assessment and ratings still need clinician input.

The clinician console supports the selected mood module rows. It flags referral to an external module, while external modules, printed severity ratings and the dedicated suicide-screening worksheet are outside this V13 implementation. The existing safety pause runs before normal interview navigation and uses its research-study wording. Exact equivalence of the entire clinical interview remains open. See [the clinical review register](clinical-review.csv) for the decisions to sign off.

## Verification and release gate

- Run the PDF verifier on the study copy and the active V13 API tests. Require every emitted clinical question and probe to match its assigned source item and require the expected path for affirmative, negative and unresolved evidence. For source edits, review the register and the source page together.
- Review both supervised and unattended paths against the study protocol and approve the project wording separately. The five scripted V13 Flask interviews completed in 5, 32, 50, 54 and 87 turns and exercised both outcomes of all 12 project gates. The selected suite passed 216 tests and 19 subtests. Targeted tests also exercise the printed rows with affirmative, negative and open clinician answers, plus the safety pause and the two V11 routing failures on pp. 38 and 46.
- Repeat fixed cases for regressions and use independent P1 trials to discover drift. Review the full visible turn and the patient profile together. The V13 harness uses local Ollama Gemma 3 4B at temperature 0.2 for both the simulator and the interviewer’s judgment in the P1 trial. The fixed replays use temperature 0.7. The recorders used synthetic responses and disposable local SQLite or JSON.
- Complete independent German-language scoring using the [empathy review sheet](empathy-review.csv). Score each dimension as 0 for absent or contradicted, 1 for partial, and 2 for clear and appropriate. Include the turn and the reason for the score. Independent ratings and a clinical sign-off are pending.
- Physical audio, the production database, concurrent clinical interview sessions, external model providers and supervised clinician use with participants remain unverified.

## Patient Agent results

Three independent V13 development runs reached their eight-turn limit. The longer run reached turn 80 and paused on an affirmative answer to the safety item. The fictional profile leaves that topic unspecified, so the bare affirmation is a simulator-grounding failure. The interviewer correctly paused. All 103 emitted question pieces across the 104 replies matched an approved string. The 104th reply was the safety pause. The longer run exposed a route risk after the simulated patient first placed an episode eight months earlier and then answered an isolated “Ja” to a last-month question. That sequence is covered by a final V13 regression which checks that the result remains unresolved. A fresh live rerun of the final change was blocked by local Ollama connection permissions. P1 can still invent information or give unsupported confirmations. Use it as a source of varied test conversations and scripted inputs for reproducible assertions.

In the 30 targeted live turns, each of eight fixed scenarios was repeated three times. V13 acknowledged explicit distress, grief and embarrassment in the respective examples, honored explicit refusal and used a literal repeat for the clarification cases. In all three repetitions of the same clarification request, the second request moved on with the item unresolved. A literal repeat can still leave the participant’s confusion unanswered. These examples verify behaviors in the tested scenarios. Independent empathy scoring is pending.

## GitHub handoff

The prepared change adds a versioned V13 directory to the local baseline of `Luzie23/local-talking-llm` on `I-A-E-Branch`. The current GitHub branch could not be contacted from this environment. Verify the destination and current branch head before pushing. Clinical source wording is included in the release tree. Local participant records, test logs, credentials, PDF and the downloaded voice model are outside the prepared change.

## Files and version history

- Delivery and routing. Active guide YAML, PDF register, interview guide, orchestrator, clinician routing and Flask app.
- Model and tests. Ollama provider temperature forwarding and default model tag, updated P1 demo, source verifier, fixed replay runner, V13 regression suite and frozen V11 fixture for compatibility checks.
- Release. V13 local launcher, repository exclusions, clinical review register and empathy review sheet.

The V13 Google Doc includes the prior V11 audit as an appendix. [Chatbot V13 — DIAMOND Wording and Routing](https://docs.google.com/document/d/1g_MTpxOcxgSid_FLJuD_ByQa4KsUznaSQJPiuWblbIw/edit)
