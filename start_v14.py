"""Install the local text environment and launch the V14 browser interview."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import venv
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
ENVIRONMENT = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
SYSTEM_PYTHON = ENVIRONMENT / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
RUNTIME = ROOT / ".runtime"


def install_environment():
    if not SYSTEM_PYTHON.is_file():
        print("Erstelle die lokale Python-Umgebung …", flush=True)
        venv.EnvBuilder(with_pip=True).create(ENVIRONMENT)

    version = subprocess.check_output(
        [str(SYSTEM_PYTHON), "-c", "import sys; print(sys.version_info[:2])"],
        text=True,
    ).strip()
    if version not in {"(3, 11)", "(3, 12)"}:
        raise RuntimeError("Die vorhandene .venv braucht Python 3.11 oder 3.12. Bitte legen Sie sie neu an.")

    marker = ENVIRONMENT / ".v14-requirements"
    digest = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    if not marker.is_file() or marker.read_text(encoding="utf-8") != digest:
        subprocess.run(
            [str(SYSTEM_PYTHON), "-m", "pip", "install", "-r", str(REQUIREMENTS)],
            cwd=ROOT, check=True,
        )
        subprocess.run([str(SYSTEM_PYTHON), "-m", "pip", "check"], cwd=ROOT, check=True)
        marker.write_text(digest, encoding="utf-8")


def check_ollama(model):
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
            models = {entry["name"] for entry in json.load(response)["models"]}
    except (URLError, OSError, ValueError, KeyError) as exc:
        raise RuntimeError("Ollama ist nicht erreichbar. Starten Sie die Ollama-App und versuchen Sie es erneut.") from exc

    model_tag = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    if model_tag not in models:
        raise RuntimeError(f"Das Modell fehlt. Führen Sie zuerst diesen Befehl aus: ollama pull {model}")


def configure_local_database():
    from dotenv import load_dotenv
    from filelock import FileLock

    load_dotenv(ROOT / ".env")
    if os.environ.get("DATABASE_URL"):
        return

    # A separate file is locked while initializing the database and writing
    # the secret so that concurrent launches reuse the same participant IDs.
    RUNTIME.mkdir(mode=0o700, exist_ok=True)
    with FileLock(RUNTIME / "setup.lock", timeout=30):
        database_path = (RUNTIME / "diamond-v14.sqlite3").as_posix()
        os.environ["DATABASE_URL"] = f"sqlite:///{database_path}"
        if not os.environ.get("PARTICIPANT_CODE_SECRET"):
            secret_path = RUNTIME / "participant-secret"
            if not secret_path.exists():
                temporary = secret_path.with_suffix(".tmp")
                with open(temporary, "w", encoding="utf-8", opener=_private_file) as secret_file:
                    secret_file.write(secrets.token_hex(32))
                temporary.replace(secret_path)
            os.environ["PARTICIPANT_CODE_SECRET"] = secret_path.read_text(encoding="utf-8").strip()

        from backend.database import models
        from backend.database.base import Base
        from backend.database.connection import engine

        Base.metadata.create_all(engine)


def _private_file(path, flags):
    return os.open(path, flags, 0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma3:4b", help="Lokales Ollama-Modell")
    parser.add_argument("--port", type=int, default=5057, help="Lokaler Web-Port (Standard 5057)")
    parser.add_argument("--enable-voice", action="store_true", help="Optionale Sprachfunktion aktivieren")
    parser.add_argument("--setup-only", action="store_true", help="Nur die Python-Pakete einrichten")
    options = parser.parse_args()
    if sys.version_info[:2] not in {(3, 11), (3, 12)}:
        parser.error("Bitte Python 3.11 oder 3.12 verwenden. Unter Windows: py -3.12 start_v14.py")
    if not 1 <= options.port <= 65535:
        parser.error("Der Port muss zwischen 1 und 65535 liegen.")

    try:
        install_environment()
        if options.setup_only:
            return 0
        if Path(sys.prefix).resolve() != ENVIRONMENT:
            return subprocess.call(
                [str(SYSTEM_PYTHON), "-X", "utf8", "-B", str(ROOT / "start_v14.py"), *sys.argv[1:]],
                cwd=ROOT,
            )
        check_ollama(options.model)
        configure_local_database()
        os.environ.setdefault("HF_HOME", str(RUNTIME / "huggingface"))
        print(f"V14 im Browser öffnen: http://127.0.0.1:{options.port}", flush=True)
        command = [
            sys.executable, "-X", "utf8", "-B", "-u", str(ROOT / "backend/app.py"),
            "--web", "--port", str(options.port), "--provider", "ollama", "--model", options.model,
        ]
        if options.enable_voice:
            command.append("--enable-voice")
        return subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"V14 konnte nicht gestartet werden: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
