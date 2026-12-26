# Chatbot V18

## Change documentation and test log, 26 December 2026

V18 continues V17 of 20 December 2026. V17 itself stays unchanged, as folder, ZIP and document. Everything that changed since 25 December is listed here.

# What changed at a glance

| Topic | V17 | V18 |
|---|---|---|
| Printed rules | Three rules missing or incomplete | Hospital stay, last-month severity and Bipolar II severity follow the PDF |
| "No" in free text | Often taken at once | Only a clear denial counts, anything else is asked once more |
| Explanations | 5 per question, often written by the model | No limit (MAGI-32), 95 fixed explanations in plain German |
| Question and disclosure in one message | Could be treated as a question only | Pauses on the safety question |
| Loss and strain | Often answered with "Verstanden." | Own short replies |
| Misprint on p. 37 | Shown as printed | Corrected and documented |
| Technical failure | Interview stuck | The same answer can be sent again |
| Early end | Not clearly marked | Stored as ended_early with its reason |

# DIAMOND flow

All printed questions for mania, hypomania and depression were compared with the PDF again. Three printed rules were missing or incomplete:

- **Hospital stay (p. 38).** A stay to prevent harm replaces the one-week criterion. The printed question about the reason is asked.
- **Last-month severity after an earlier phase (p. 48).** Distress and impairment in the last month are asked when only an earlier phase was found.
- **Bipolar II severity (p. 52).** It now has its own two questions.

**Corrected misprint (p. 37).** The PDF prints "Mussten Hat dieses Problem Ihre Funktionsfähigkeit beeinträchtigt". The chatbot now asks "Hat dieses Problem …". Both versions are kept in the source register under corrected_misprints. All other printed questions are unchanged.

# Safety

- **A question and a disclosure in one message.** "Ich verstehe die Frage nicht, ich habe einen Plan." did not pause the interview. This gap is older than V18. On the safety question a message now counts as a request for an explanation only if it contains nothing else.
- **Plain requests are explained.** "Was heißt oft?" or "Was meinen Sie mit geplant?" get the explanation and no pause.
- **Unchanged.** A phrase from the safety list always pauses. This also happens for "Mir war alles zu viel.", because "alles zu viel" is on the list. Whether it should stay there is a clinical decision.

# More careful reading of answers

- **Only a clear denial counts at once.** Any other "no" in free text is asked once more before a block is skipped. The same applies to a "yes" that contradicts a clear denial.
- **Last month.** "Hatten Sie dieses Gefühl im letzten Monat?" answered with "Ja, im Frühjahr." opened the block for a current phase. The interview then took 73 replies instead of 56. An earlier time now leads to one more question. It is never turned into a "no".
- **Details.** "Fast jeden Tag", "others noticed it" and the reason for a hospital stay count only if the whole reply is understood. Otherwise the printed question is asked once. "Ja, ich war immer müde, aber nur nach der Nachtschicht." and "Ich hatte Stress. Jeden Tag." no longer count as "nearly every day".
- **Reason for guilt.** It is asked after every "yes", unless a concrete reason was given. "Wegen allem Möglichen" is no reason.
- **Suspected cause.** Whether a medicine or an illness triggered the episode is always asked and never guessed from a free reply.
- **Dates.** The usual spellings are understood ("1.4.", "01/04/2026", "20 nov", "zwanzigsten November"). If a period ended before the last month, the last month is asked again, also when the dates were given in the description.
- **Just over is still last month.** "Ja, aber jetzt nicht mehr." is not treated as long ago.
- **"More than ever" is no denial.** "So euphorisch war ich noch nie!" was stored as "no" and is now clarified.
- **Side remarks.** "Mein Hund bellt gerade ganz laut." was stored as "easily distracted: yes". The question is now asked again.
- **Degree of distress.** "Ein wenig, vor allem wegen der Schulden." is accepted as an answer.

# Explanations and loops

- **No limit.** Participants can ask for an explanation as often as they like. It uses up no attempt and skips no question, as MAGI-32 demands.
- **No loop.** Without a usable model sentence, the fixed explanation and the printed question alternate. If an ordinary answer is wrongly read as a request, the limit of four unclear replies still applies. Off-topic replies stay limited to two in a row.
- **Fixed texts.** 85 questions received a fixed explanation in plain German, 95 in total. The model no longer has to write one.
- **Requests without a question mark** such as "Bitte einfacher formulieren" or "Wie bitte" are recognised.
- **Long conversations stay fast.** The prompt for the Question Agent keeps the first and the seven latest turns.

# Conversation quality

- **Loss.** 24 fictional replies were sent to the live model. Three of six losses, for example "kurz davor habe ich mein Baby verloren", received only "Verstanden." They now receive "Das tut mir leid." or a similar short sentence.
- **Strain.** Tiredness, quarrels or unpleasant states receive a small sign of attention, for example "Das klingt anstrengend."
- **Denials stay neutral.** "Niemand ist gestorben." receives no sympathy.
- **Self-blame** ("alles meine Schuld") is recognised as a burden.
- **Honest about being a program.** "Bist du ein Mensch oder ein Roboter?" is answered by a fixed rule, with every model.

# Pause, end and interruption (part of MAGI-38)

- An early end is stored as ended_early with its reason, never as completed. Database and JSON file show the same status.
- After a technical failure the turn is undone and the same answer can be sent again. The text stays in the input field.
- A model call has a time limit (LLM_TIMEOUT_SECONDS, default 180) and a maximum length, so a frozen model cannot block the interview.
- Still open: resuming after a server restart or with the same participant code.

# Tests

Final run on 26 December 2026: **1133 passed, 0 failed, 3 skipped.** The three skipped tests need a key for a cloud model. 100 random interviews followed the rules of the PDF without a difference. A combined test puts 23 requests for an explanation together with 28 statements, in four orders, and all of them are told apart correctly on the safety question.

Two files, tests/test_patient_agent_p4.py and tests/test_patient_agent_profiles.py, run the patient agent and print its answers, but they check nothing. They ran without an error and are not counted.

**Live interviews on the V18 code with gemma3:4b and fictional answers.** Run without the browser, so the times are pure processing time.

| Case | Replies | Average | 95 % within | Longest | Result |
|---|---|---|---|---|---|
| Bipolar I pattern | 35 | 2.0 s | 4.4 s | 5.6 s | Completed |
| Bipolar II pattern | 57 | 2.8 s | 6.4 s | 9.1 s | Completed |
| Depression pattern | 31 | 3.4 s | 4.5 s | 7.7 s | Completed |

The three interviews ran on the V18 code of the afternoon. After them, only the short replies to loss, strain and lost pleasure and the handling of requests on the safety question were refined. The model takes 2.3 GB of memory.

**Comparison of local models.** 48 difficult, mostly indirect sentences written by Codex, whole chatbot, two interviews in parallel, on the state of the morning of 26 December:

| | gemma3:4b | ministral-3:3b | ministral-3:8b |
|---|---|---|---|
| Correct at the first reply | 21 | 24 | 29 |
| Clear "yes" or "open" stored as "no" | 0 | 0 | 0 |
| "Yes" although a detail was missing | 8 | 4 | 2 |
| Clear sentence asked once more | 19 | 20 | 17 |
| Median time | 7.5 s | 7.2 s | 18.5 s |
| Size on disk | 3.4 GB | 3.0 GB | 6.0 GB |

gemma3:4b stays the default because its replies to side remarks are more human. ministral-3:3b is an equal alternative. ministral-3:8b is too slow and too large for computers with 8 GB. This is one run on an M5 Mac with 16 GB.

**Changed older tests.** Four tests were changed on purpose: a technical pause can now be continued, an approved explanation comes before model wording, one test used fixed November dates as "last month", and one expected the limit of five explanations.

# Review by Codex

Codex (Astra) reviewed this work in 43 rounds on 25 and 26 December. Confirmed findings were corrected and tested, and the review was repeated. The last round found no new defect of medium or high likelihood and rated V18 "ready with documented limits": for supervised research with fictional data in which a clinician reads every transcript. Astra did not test the live model or the browser.

Claude and Astra also scored V18 separately and then discussed the differences: empathy 75, structure of the DIAMOND PDF 89, consistency with the project rules 69, efficiency 75, need for a RAG system 9 (of 100). The scores of the project team are still to be added.

# Open points

- **Clinical approval (MAGI-81).** Explanations, follow-up questions, the pause rule, the safety list and the shortened paths are project decisions and need sign-off.
- **Suicide screening (pp. 125-126).** Not implemented. The project team clarifies this in the week after 26 December. The question about suicidality inside the depression module is asked and pauses the interview.
- **Opening questions (pp. 7-8).** Decided on 26 December: they are not asked.
- **Unnecessary questions (MAGI-84).** The system prefers one question too many over a lost one. The KPI limit of 10 % has not been measured in complete interviews.
- **Computers with 8 GB and Windows (MAGI-86).** Not tested yet.
- **Full reply and times per turn (MAGI-82).** The database does not store them yet.
- **Text rules have limits.** Unusual wordings can still lead to an extra question, a missed detail or a neutral reply to a burden.
- **PDF verifier.** scripts/verify_diamond_pdf.py was not run because pdfplumber was not installed. The guide checks every clinical text against the register at start.
- **One interview per server.** Parallel interviews need separate servers.

# Files

- **New.** tests/test_session_lifecycle.py, docs/Chatbot-V18.md, docs/test-log-v18.txt
- **Renamed.** start_v17.py to start_v18.py, v17-smoke.yml to v18-smoke.yml
- **Changed, dialogue.** app.py, interview_guide.py, llm_provider.py, session_record.py, agents/answer_evidence.py, agents/interview_orchestrator.py, agents/judgment_agent.py, agents/printed_routes.py, agents/question_agent.py, diamond_mood_de.yaml, diamond_source_register.json
- **Changed, browser.** frontend/conversation.js, frontend/index.html
- **Changed, data.** database/recorder_repository.py
- **Changed, tests and release.** test_diamond_mood.py, test_interview_flow.py, test_llm_provider.py, test_v13_delivery.py, test_v17_fidelity.py, scripts/smoke_text.py, README.md, .env.example
- **Not in the package.** .env, .venv, databases, session records and participant data
