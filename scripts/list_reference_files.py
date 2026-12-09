"""List the files the tests look for that are not distributed with the package.

    python scripts/list_reference_files.py [--missing]

Windows AQUATOX reference outputs and studies that may not be redistributed are kept out of the
repository. A test that needs one is skipped and names the file. Put the files at the listed paths
(relative to the repository root), or set ``AQUATOX_PY_REFERENCES`` to a folder that holds them
(same relative path or the bare file name); ``conftest.py`` links them in when a test asks.
"""
import ast
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wanted():
    out = {}
    for p in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("needs_file", "untracked_file"):
                for a in n.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        out.setdefault(a.value, set()).add(p.name)
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    only_missing = "--missing" in argv
    refs = os.environ.get("AQUATOX_PY_REFERENCES")
    for path, tests in sorted(wanted().items()):
        here = (ROOT / path).exists() or (refs and ((Path(refs) / path).exists()
                                                    or (Path(refs) / Path(path).name).exists()))
        if only_missing and here:
            continue
        print(f"{'ok     ' if here else 'missing'}  {path}   ({', '.join(sorted(tests))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
