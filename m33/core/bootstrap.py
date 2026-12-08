"""Auto-venv bootstrap helper checking local .venv, workspace parent ../.venv, and legacy paths."""

import importlib.util
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def find_project_python():
    """Return ordered list of candidate virtual environment Python executables."""
    return (
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT.parent / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv" / "bin" / "python",
        PROJECT_ROOT.parent / ".venv" / "bin" / "python",
    )


def ensure_project_venv(script_file, required=("numpy", "PIL", "matplotlib")):
    """If required packages are missing in current interpreter, re-exec with the workspace .venv."""
    if all(importlib.util.find_spec(pkg) is not None for pkg in required):
        return
    cur = Path(sys.executable).resolve()
    for candidate in find_project_python():
        if candidate.is_file() and candidate.resolve() != cur:
            print(f"[M33 v3] Tự động chuyển sang môi trường chuẩn: {candidate}", flush=True)
            raise SystemExit(
                subprocess.call(
                    [str(candidate), "-X", "utf8", "-B", "-u", str(Path(script_file).resolve()), *sys.argv[1:]]
                )
            )
