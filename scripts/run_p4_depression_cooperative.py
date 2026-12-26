"""Run independent P1 interviews through the participant-facing text and safety path."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--out", type=Path, default=ROOT / "session_records")
    args = parser.parse_args()
    if min(args.runs, args.limit) < 1:
        parser.error("Use positive run and turn counts.")
    os.environ["DATABASE_URL"] = "sqlite://"
    import app
    from backend.agents.patient_agent import PatientAgent
    from llm_provider import create_llm
    from session_record import SessionRecorder

    model = create_llm("ollama", args.model, temperature=0.2)
    profile = json.loads((ROOT / "study_content/patient_profiles/P4_depression_cooperative.json").read_text())    
    args.out.mkdir(exist_ok=True, parents=True)
    for _ in range(args.runs):
        directory = Path(tempfile.mkdtemp(prefix="p4-", dir=args.out))
        app.interview.reset()
        app.recorder = SessionRecorder(app.interview, directory=str(directory), database_enabled=False)
        app.recorder.start(study_mode="patient_simulation")
        app.recorder.metadata.update(
            profile_id=profile["profile_id"],
            profile_version=profile.get("profile_version", "1.0"),
            interaction_style=profile["interaction_style"],
            clinical_profile=profile["clinical_profile"],
            run_id=directory.name,
            model=args.model,
            patient_temperature=0.2,
        )
        app.llm = model
        patient = PatientAgent(model, profile)
        client = app.app.test_client()
        visible = client.get("/api/interview/start").get_json()["message"]
        history = []
        with (directory / "conversation.jsonl").open("x", encoding="utf-8") as file:
            for number in range(1, args.limit + 1):
                item = app.interview.current_question()["id"]
                answer = patient.reply(visible, history)
                history.append({"question": visible, "answer": answer})
                response = client.post("/api/chat", json={"text": answer})
                if response.status_code != 200:
                    raise RuntimeError(response.get_json())
                result = response.get_json()
                row = dict(turn=number, item=item, question=visible, patient=answer, **result)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                visible = result["response"]
                if result["finished"] or app.interview.paused:
                    break
        print(f"{directory}: {number} turns, finished={result['finished']}, paused={app.interview.paused}")


if __name__ == "__main__":
    main()
