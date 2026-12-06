#!/bin/zsh
set -e

v13_project_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
v8_project_dir="$HOME/Downloads/V8"
v13_python="${V13_PYTHON:-$v13_project_dir/.venv-mac/bin/python}"
if [[ ! -x "$v13_python" && -z "${V13_PYTHON:-}" ]]; then
    v13_python="$v8_project_dir/.venv-mac/bin/python"
fi
if [[ ! -x "$v13_python" ]]; then
    print -u2 'Bitte zuerst die V13-Abhängigkeiten installieren oder V13_PYTHON setzen.'
    exit 1
fi

cd "$v13_project_dir"
if [[ ! -d tts_models && -d "$v8_project_dir/tts_models" && -z "${PIPER_MODELS_DIR:-}" ]]; then
    export PIPER_MODELS_DIR="$v8_project_dir/tts_models"
fi
export HF_HOME="${HF_HOME:-$v13_project_dir/.runtime/huggingface}"

if [[ ! -f .env && -z "${DATABASE_URL:-}" ]]; then
    umask 077
    mkdir -p .runtime
    export DATABASE_URL="sqlite:///$v13_project_dir/.runtime/diamond-v13.sqlite3"
    if [[ -z "${PARTICIPANT_CODE_SECRET:-}" ]]; then
        v13_participant_secret="$("$v13_python" -B - <<'PY'
from fcntl import LOCK_EX, flock
from pathlib import Path
from secrets import token_hex

path = Path('.runtime/participant-secret')
with path.open('a+') as secret_file:
    flock(secret_file.fileno(), LOCK_EX)
    secret_file.seek(0)
    secret = secret_file.read().strip()
    if not secret:
        secret = token_hex(32)
        secret_file.write(secret)
    print(secret)
PY
)"
        export PARTICIPANT_CODE_SECRET="$v13_participant_secret"
    fi
    "$v13_python" -B - <<'PY'
from backend.database import models
from backend.database.base import Base
from backend.database.connection import engine

Base.metadata.create_all(engine)
PY
fi

exec "$v13_python" -B -u backend/app.py --web --port "${V13_PORT:-5057}" --provider ollama --model "${V13_MODEL:-gemma3:4b}"
