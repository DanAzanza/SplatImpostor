"""Host CLI wrapper running FoliageSplatLOD headless Blender tests and Visual-QA."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WINDOWS_BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")


def resolve_blender_bin() -> str:
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    if DEFAULT_WINDOWS_BLENDER.exists():
        return str(DEFAULT_WINDOWS_BLENDER)
    which = shutil.which("blender")
    if which:
        return which
    raise FileNotFoundError(
        "Could not locate Blender 5.3+. Set BLENDER_BIN to your blender executable."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FoliageSplatLOD headless Blender Visual-QA")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="Flags forwarded to Blender script")
    args = parser.parse_args()

    blender = resolve_blender_bin()
    script = REPO_ROOT / "tests" / "blender" / "run_blender_tests.py"
    forwarded = [a for a in args.extra if a != "--"]
    cmd = [
        blender,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
    ]
    if forwarded:
        cmd.extend(["--", *forwarded])
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(REPO_ROOT))


if __name__ == "__main__":
    sys.exit(main())
