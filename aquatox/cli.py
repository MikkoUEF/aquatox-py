# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""The ``aquatox-py`` command: ``aquatox-py run <options>`` runs a study, with the options of
``aquatox-py run --help``."""
import sys


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run":
        from . import _main_cli
        return _main_cli.main(argv[1:], prog="aquatox-py run")
    if argv and argv[0] in ("-V", "--version"):
        from importlib.metadata import version
        print("aquatox-py", version("aquatox-py"))
        return 0
    print("usage: aquatox-py run [options]   (aquatox-py run --help for the options)\n"
          "       aquatox-py --version")
    return 0 if argv and argv[0] in ("-h", "--help") else 2


if __name__ == "__main__":
    sys.exit(main())
