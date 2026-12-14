"""Run the quad pipeline from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ego_stereo.quad import main

if __name__ == "__main__":
    main()
