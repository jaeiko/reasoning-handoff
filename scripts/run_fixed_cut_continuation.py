"""Use this checkout, including when another handoff checkout is installed editable."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handoff.fixed_cuts.run import main  # noqa: E402

if __name__ == "__main__":
    main()
