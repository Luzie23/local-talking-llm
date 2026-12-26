import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.agents.patient_agent import PatientAgent
from backend.llm_provider import create_llm


PROFILES = [
    "P4_depression_cooperative.json",
    "P5_depression_reluctant.json",
    "P6_depression_vague.json",
]

QUESTIONS = [
    "Wie ging es Ihnen in den letzten Wochen emotional?",
    "Können Sie beschreiben, was sich in Ihrem Alltag verändert hat?",
    "Haben Sie noch Freude an Dingen, die Ihnen früher Spaß gemacht haben?",
    "Wie sieht ein typischer Tag bei Ihnen momentan aus?",
    "Wie wirkt sich das Ganze auf Ihre Arbeit aus?",
    "Haben Sie das Gefühl, dass Sie sich ausreichend konzentrieren können?",
    "Wie sieht es momentan mit Ihren sozialen Kontakten aus?",
    "Gibt es noch etwas, das Sie besonders belastet?",
]


llm = create_llm("ollama", "gemma3:4b", temperature=0.2)

for filename in PROFILES:
    profile_path = ROOT / "study_content/patient_profiles" / filename

    with profile_path.open(encoding="utf-8") as file:
        profile = json.load(file)

    patient = PatientAgent(llm, profile)

    print("\n" + "=" * 65)
    print(f"PROFILE: {profile['profile_id']}")
    print(f"INTERACTION STYLE: {profile['interaction_style']}")
    print("=" * 65)

    history = []

    for question in QUESTIONS:
        answer = patient.reply(question, history)

        print("\nFRAGE:", question)
        print("PATIENT:", answer)

        history.append({
            "question": question,
            "answer": answer,
        })