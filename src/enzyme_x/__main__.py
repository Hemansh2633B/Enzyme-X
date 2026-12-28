"""`python -m enzyme_x` — same entry point as the `enzyme-x` console script.

Packaged installs run this module rather than the generated console script so the launcher does
not depend on a rewritten shebang; a source checkout can use either spelling.
"""

from __future__ import annotations

from enzyme_x.cli.main import app

if __name__ == "__main__":  # pragma: no cover - exercised by the CLI smoke test
    app(prog_name="enzyme-x")
