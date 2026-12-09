"""``python main.py <options>`` = ``aquatox-py run <options>`` (kept for scripts and tests)."""
import sys

from aquatox import _main_cli

if __name__ == "__main__":
    sys.exit(_main_cli.main())
else:
    sys.modules[__name__] = _main_cli
