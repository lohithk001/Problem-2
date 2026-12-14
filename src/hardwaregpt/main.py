"""Package entry point for `python -m hardwaregpt.main`."""

from __future__ import annotations

import sys

from hardwaregpt.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
