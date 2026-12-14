"""EGO stereo point clouds."""

import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The serialized checkpoint uses absolute imports from core and Utils.
sys.path.insert(0, str(ROOT / "vendor/ffs"))
if (ROOT / ".deps").is_dir():
    site.addsitedir(str(ROOT / ".deps"))
