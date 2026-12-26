"""Start the release in a temporary project and exercise the text interview over HTTP."""
import argparse
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemma3:4b"


class OllamaTagsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/api/tags":
            self.send_error(404)
            return
        body = json.dumps({"models": [{"name": MODEL}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def test_ollama():
    with ThreadingHTTPServer(("127.0.0.1", 11434), OllamaTagsHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()


def get_json(address, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    with urlopen(Request(address + path, data=data, headers=headers), timeout=10) as response:
        return json.load(response)


def wait_for_start(address, process):
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError(f"V18 exited during startup ({process.returncode}).")
        try:
            return get_json(address, "/api/interview/start")
        except URLError:
            time.sleep(1)
    raise RuntimeError("V18 did not start within 120 seconds.")


def verify(address, process):
    opening = wait_for_start(address, process)
    assert opening["question"] and opening["question"] in opening["message"]
    assert opening["voice_enabled"] is False
    for path, body in (("/api/interview/start/audio", None), ("/api/chat/audio", {})):
        try:
            get_json(address, path, body)
        except HTTPError as exc:
            assert exc.code == 403
        else:
            raise AssertionError(f"Voice endpoint is active during a text-only launch: {path}")
    session = get_json(address, "/api/interview/session", {
        "research_consent": True, "audio_consent": False, "experimental_condition": "logo_text",
        "consent_version": "v1",
    })
    assert session["success"] and session["session_id"]
    reply = get_json(address, "/api/chat", {"text": "Bitte überspringen.", "session_id": session["session_id"]})
    assert "neue Projekte" in reply["response"] and not reply["finished"]
    reply = get_json(address, "/api/chat", {"text": "Ja, auf jeden Fall.", "session_id": session["session_id"]})
    assert "im letzten Monat" in reply["response"] and not reply["finished"]
    print("Text preview, consent, disabled voice routes, refusal and affirmative routing passed.")


def terminate(process):
    if os.name == "nt":
        subprocess.run(["taskkill", "/pid", str(process.pid), "/t", "/f"], capture_output=True)
    else:
        os.killpg(process.pid, signal.SIGTERM)
    process.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5059)
    parser.add_argument("--test-ollama", action="store_true", help="Use a local model-list fixture for CI")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="Diamond V18 ") as directory:
        project = Path(directory) / "V18"
        project.mkdir()
        for name in ("backend", "frontend", "study_content"):
            shutil.copytree(ROOT / name, project / name, ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("requirements.txt", "start_v18.py"):
            shutil.copy2(ROOT / name, project / name)
        environment = os.environ.copy()
        for name in ("DATABASE_URL", "PARTICIPANT_CODE_SECRET", "PYTHONPATH", "DIAMOND_REVIEW_CONSOLE"):
            environment.pop(name, None)
        with test_ollama() if options.test_ollama else nullcontext():
            process = subprocess.Popen(
                [sys.executable, "-X", "utf8", "start_v18.py", "--port", str(options.port)],
                cwd=project, env=environment, start_new_session=os.name != "nt",
            )
            try:
                verify(f"http://127.0.0.1:{options.port}", process)
            finally:
                if process.poll() is None:
                    terminate(process)


if __name__ == "__main__":
    main()
