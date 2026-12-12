"""One-click Windows .exe build pipeline for KTRI Traffic Counter AI."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "KTRI_Traffic_Counter.spec"
DIST_ROOT = ROOT / "dist"
EXE_PATH = DIST_ROOT / "KTRI_Traffic_Counter.exe"


def main() -> int:
    if not SPEC_PATH.is_file():
        print(f"ERROR: Spec file not found: {SPEC_PATH}", file=sys.stderr)
        return 1

    # Remove legacy onedir folder so dist/ contains one clean standalone .exe
    legacy_dir = DIST_ROOT / "KTRI_Traffic_Counter"
    if legacy_dir.is_dir():
        shutil.rmtree(legacy_dir, ignore_errors=True)

    # Prefer project .venv Python if available and current interpreter is not already it
    venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_python) if venv_python.is_file() else sys.executable

    cmd = [
        py_exe,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        str(SPEC_PATH),
    ]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        print(f"ERROR: PyInstaller build failed with exit code {res.returncode}", file=sys.stderr)
        return res.returncode

    if not EXE_PATH.is_file():
        print(f"ERROR: Standalone executable not produced: {EXE_PATH}", file=sys.stderr)
        return 1

    # Copy any existing arrow calibration presets alongside the standalone .exe
    src_presets = ROOT / "presets"
    if src_presets.is_dir():
        dst_presets = DIST_ROOT / "presets"
        dst_presets.mkdir(parents=True, exist_ok=True)
        for item in src_presets.glob("*.json"):
            shutil.copy2(item, dst_presets / item.name)

    # Seed dist/session_state.json from workspace session_state.json if dist/ has no active events yet
    src_session = ROOT / "session_state.json"
    dst_session = DIST_ROOT / "session_state.json"
    if src_session.is_file():
        should_seed = not dst_session.is_file()
        if not should_seed:
            try:
                import json

                with open(dst_session, "r", encoding="utf-8") as f:
                    dst_data = json.load(f)
                if not dst_data.get("events") and not dst_data.get("unidentified_items"):
                    should_seed = True
            except Exception:
                should_seed = True
        if should_seed:
            shutil.copy2(src_session, dst_session)

    print(f"\nBUILD SUCCESS (SINGLE FILE): {EXE_PATH} ({EXE_PATH.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
