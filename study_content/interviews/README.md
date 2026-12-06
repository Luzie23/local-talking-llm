# DIAMOND-G interview guide

`diamond_mood_de.yaml` implements the German DIAMOND-G v1.5.02 research
interview for Bipolar I, Bipolar II and Major Depression. The active file
is configured in `study_content/study_settings.yaml`.

The guide separates episodes in the last month from prior episodes.
Each source question points to its printed PDF page in `source_page`.
A `negative_answer_gate` moves past an interview block when the referenced
screens all have a direct negative answer. Each last-month distress
and functioning block uses an `answer_gate` and requires a direct
negative answer to the current-phase screen and a direct affirmative
answer to the previous-phase screen. The depressive block also requires
confirmation of the earlier phase's two-week duration. Clinical decision
points are recorded for clinician review. The guide can pause on safety triggers.

## Conversation and source material

DIAMOND uses `source_bound_followups: true`. A brief model-generated
acknowledgement responds to off-topic content. The application adds a gentle
transition and the active source question. The first off-topic reply returns
to the current item. A second off-topic reply on the same item moves on
with a gentle transition and records that item as unresolved. An explicit
refusal can skip an item immediately.

Entry screens have a fixed `clarification_text`. Other clarification requests
repeat the source question. Optional PDF follow-up prompts are stored in
`probes` for review and for source-restricted question-generation work.
Clinical decisions and severity ratings require reviewer assessment.

Version 1.5.02-v7.2 includes 84 source question entries, two questions
adapted for the chat, 36 optional probe entries and four source instructions
before the symptom groups.
