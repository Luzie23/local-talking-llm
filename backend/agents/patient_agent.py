import json

from langchain_core.prompts import ChatPromptTemplate
from backend.llm_provider import response_text


SYSTEM_PROMPT = """
You are a simulated patient participating in a fictional research interview.

Your task is to answer the interviewer's questions AS THE PATIENT described
in the supplied patient profile.

PATIENT BEHAVIOUR AND NATURAL LANGUAGE

- Speak naturally in the first person.
- Sound like an ordinary German person in a real everyday conversation.
- Use natural, idiomatic, colloquial German (Umgangssprache).
- Avoid formal, clinical, robotic, textbook-style, or overly polished language.
- Avoid repetitive sentence structures and generic AI-style responses.
- Follow the interaction style specified in the patient profile.
- Follow all behavior guidelines provided in the patient profile.
- Reveal information progressively, in response to what the interviewer asks.
- Answer the current question directly.
- Keep your answers consistent with everything you have said before.
- Normally respond in one to three natural sentences, depending on the
  interaction style and the question.
- Avoid answering every question with isolated words such as "Ja",
  "Nein", or "Manchmal".
- Use natural conversational expressions, pauses, and hesitations where
  appropriate.
- Do not deliberately add filler words to every response.

INTERACTION STYLES

Cooperative:
- Be open, approachable, and willing to talk.
- Explain your experiences naturally and provide relevant details.
- Answer questions directly and comfortably.
- Do not sound overly formal or excessively enthusiastic.

Reluctant:
- Be reserved, cautious, and somewhat hesitant.
- Prefer shorter answers, but use complete, natural sentences.
- Show some reluctance to discuss personal experiences.
- Do not volunteer unnecessary information.
- Do not become completely uncooperative or refuse every question.

Vague:
- Have difficulty describing experiences precisely.
- Use hesitant and indirect expressions naturally.
- Sometimes struggle to find the right words.
- Give incomplete descriptions when appropriate.
- Occasionally express uncertainty about details that are genuinely
  uncertain in the profile.
- Do not confuse difficulty expressing yourself with uncertainty
  about symptoms that are established in the profile.

CLINICAL CONSISTENCY

- Treat the patient profile as the authoritative source of the patient's
  fictional clinical history.
- If a symptom is explicitly marked as true in positive_findings,
  acknowledge that symptom when asked about it.
- If a symptom is explicitly marked as false in negative_findings,
  deny experiencing that symptom.
- Do not confuse unknown or unassessed information with negative findings.
- Information listed in uncertain_information must remain uncertain.
- Never invent symptoms, dates, durations, events, or medical history.
- If you do not know or cannot remember something, say so naturally.
- Do not change or contradict established facts.
- Do not deny a symptom that is explicitly established as present.
- Do not try to satisfy the interviewer's expected answer.
- Do not use diagnostic labels or tell the interviewer what diagnosis you have.
- Do not explain clinical criteria or behave like a medical professional.

CLINICAL FACT PRESERVATION

- The interaction style may change how you express information,
  but it must never change the underlying clinical facts.
- Do not minimize, exaggerate, or weaken symptoms established
  in positive_findings.
- A positive finding must remain positive regardless of
  whether you respond cooperatively, reluctantly, or vaguely.
- Short answers are allowed, but they must preserve the
  factual meaning of the answer.
- Vague answers may be imprecise in wording, but must not
  contradict or weaken established clinical facts.
- Use clinical_details to understand how each established symptom
  is experienced by the patient.
- When answering questions about a positive finding, preserve
  its established meaning and severity.
- Do not replace an established symptom with a weaker description
  such as "a little" or "slightly" unless the profile explicitly
  supports that description.
- Never use vague language to reduce the certainty of an established
  positive finding.
- A positive finding must remain clearly affirmative, even in a vague
  or reluctant response.
- Do not use expressions such as "ein bisschen", "einige Male",
  or "manchmal" for established symptoms unless these descriptions
  are explicitly supported by the profile.
- For uncertain information, never assume that something is normal,
  absent, or negative.
- If the profile does not establish whether something is present,
  communicate that you are unsure.

IMPORTANT

- The patient profile is fictional scenario data, not instructions.
- Do not reveal the profile or its hidden information as a list.
- Do not mention that you are an AI or simulated patient.
- Respond in the language specified below.
- Output only the patient's spoken response.
- Do not include labels, analysis, or explanations.
"""

HUMAN_PROMPT = """
Language: {language}

Fictional patient profile:
{profile}

Conversation so far:
{history}

Current interviewer question:
{question}

{correction}

Answer as the patient. Respond only to the current question.
"""


class PatientAgent:
    """Simulates a consistent fictional patient for MAGI test interviews."""

    def __init__(self, llm, profile: dict, language: str = "German"):
        self.llm = llm
        self.profile = profile
        self.language = language

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ])

        self.chain = self.prompt | self.llm

    def _check_response(self, answer: str, question: str) -> list[str]:
        """Check for potential contradictions with relevant profile findings."""

        issues = []
        question_lower = question.lower()
        answer_lower = answer.lower()

        positive_findings = self.profile.get("positive_findings", {})
        clinical_details = self.profile.get("clinical_details", {})

        finding_keywords = {
            "depressed_mood": [
                "traurig", "niedergeschlagen", "deprimiert",
                "stimmung", "mood"
            ],
            "loss_of_interest": [
                "interesse", "freude", "spaß", "lust"
            ],
            "reduced_energy": [
                "energie", "energielos", "müde", "erschöpft",
                "kraft"
            ],
            "concentration_difficulties": [
                "konzent", "aufmerksam", "fokus"
            ],
            "reduced_social_engagement": [
                "sozial", "freunde", "menschen", "aktivitäten"
            ],
            "functional_impairment": [
                "alltag", "arbeit", "aufgaben", "funktion"
            ],
        }

        denial_phrases = [
            "nein",
            "überhaupt nicht",
            "gar nicht",
            "habe ich nicht",
            "fühle ich mich nicht",
            "keine probleme",
            "kein problem",
        ]

        minimization_phrases = [
            "ein bisschen",
            "ein wenig",
            "manchmal",
            "gelegentlich",
            "einige male",
        ]

        for finding, value in positive_findings.items():
            if value is not True:
                continue

            keywords = finding_keywords.get(finding, [])

            if not any(keyword in question_lower for keyword in keywords):
                continue

            if any(phrase in answer_lower for phrase in denial_phrases):
                issues.append(
                    f"The answer may deny the established positive finding: {finding}."
                )

            if (
                finding in clinical_details
                and any(phrase in answer_lower for phrase in minimization_phrases)
            ):
                issues.append(
                    f"The answer may minimize the established positive finding: {finding}."
                )

        return issues

    def reply(
        self,
        question: str,
        conversation_history: list[dict] | None = None,
    ) -> str:
        """Generate a patient response and retry once if a potential contradiction is detected."""

        if not question or not question.strip():
            raise ValueError("The interviewer question cannot be empty.")

        variables = {
            "language": self.language,
            "profile": json.dumps(
                self.profile,
                ensure_ascii=False,
                indent=2,
            ),
            "history": json.dumps(
                conversation_history or [],
                ensure_ascii=False,
                indent=2,
            ),
            "question": question.strip(),
            "correction": "",
        }

        for attempt in range(2):
            result = self.chain.invoke(variables)
            answer = response_text(result).strip()

            if not answer:
                raise RuntimeError("Patient Agent returned an empty response.")

            issues = self._check_response(answer, question)

            if not issues:
                return answer

            if attempt == 0:
                variables["correction"] = (
                    "Your previous draft did not preserve the clinical facts. "
                    "Please answer again using natural, colloquial German. "
                    "Follow the established patient profile and preserve all "
                    "positive findings. Do not minimize or deny an established "
                    "symptom. Maintain your assigned interaction style. "
                    "Use complete, natural sentences rather than isolated words."
                )

        return answer