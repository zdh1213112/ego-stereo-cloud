"""Open a recording with the Rerun viewer bundled with the installed SDK."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ego_stereo  # noqa: F401

if __name__ == "__main__":
    runpy.run_module("rerun_cli", run_name="__main__")
