import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.agents.patient_agent import PatientAgent
from backend.llm_provider import create_llm


profile_path = ROOT / "study_content/patient_profiles/P4_depression_cooperative.json"

with profile_path.open(encoding="utf-8") as file:
    profile = json.load(file)

llm = create_llm("ollama", "gemma3:4b", temperature=0.2)

patient = PatientAgent(llm, profile)

questions = [
    "Haben Sie sich in den letzten Wochen traurig oder niedergeschlagen gefühlt?",
    "Haben Sie in letzter Zeit weniger Interesse oder Freude an Dingen gehabt?",
    "Haben Sie sich häufig energielos gefühlt?",
    "Wie haben Sie in letzter Zeit geschlafen?",
]

history = []

for question in questions:
    answer = patient.reply(question, history)

    print("\nFRAGE:", question)
    print("PATIENT:", answer)

    history.append({
        "question": question,
        "answer": answer,
    })