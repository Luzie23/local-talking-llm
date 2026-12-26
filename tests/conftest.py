"""Make both import styles (`agents...` and `backend.agents...`) work for every single test file."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "backend", ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
