import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import os
import shutil
import pytest

#: The repository root; ``needs_file`` paths are relative to it.
ROOT = pathlib.Path(__file__).resolve().parent


#: Large inputs that are not distributed (Windows reference outputs, partner studies): put them in
#: the repository at the path a test names, or set AQUATOX_PY_REFERENCES to a folder holding them
#: (same relative path, or the bare file name); they are linked in on first use.
#: ``python scripts/list_reference_files.py`` lists what the tests look for.
REFERENCES = os.environ.get("AQUATOX_PY_REFERENCES")


def _link_reference(p):
    dest = ROOT / p
    if not REFERENCES or dest.exists():
        return
    for src in (pathlib.Path(REFERENCES) / p, pathlib.Path(REFERENCES) / pathlib.Path(p).name):
        if src.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                dest.symlink_to(src.resolve())
            except OSError:
                shutil.copy2(src, dest)
            return


def missing_files(paths):
    """The paths (relative to the repository root) that are not present."""
    for p in paths:
        _link_reference(p)
    return [p for p in paths if not (ROOT / p).exists()]


def _skip_reason(missing):
    return ("needs a file that is not distributed with the package (place it at this path or "
            "set AQUATOX_PY_REFERENCES; scripts/list_reference_files.py lists them): "
            + ", ".join(str(p) for p in missing))


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run tests marked slow (or set AQUATOX_RUN_SLOW=1)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a run of tens of minutes, skipped unless --runslow")
    config.addinivalue_line(
        "markers",
        "needs_file(*paths): the test reads these files (relative to the repository "
        "root), which a clean checkout does not have (the partner study folder, the study "
        "files in the root, tests/references/); it is skipped, naming the file, "
        "when one is absent")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """The one place a test that needs an untracked file is skipped (Phase J,
    J0): before any fixture of the test runs, so a module fixture reading the
    file is never reached."""
    paths = [p for mark in item.iter_markers("needs_file") for p in mark.args]
    missing = missing_files(paths)
    if missing:
        pytest.skip(_skip_reason(missing))


#: Files the package does not distribute (``--with-finnish_study`` of the export adds the study).
NOT_DISTRIBUTED = ("LakePyhajarviFinland.txt",)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A failure whose exception names a file that is not distributed (and is absent) is a skip:
    only the exception text is read, never the test's source."""
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.excinfo is not None:
        # Windows paths: backslashes (doubled in a repr) read as one slash
        text = "/".join(s for s in call.excinfo.exconly().replace(chr(92), "/").split("/") if s)
        for name in NOT_DISTRIBUTED:
            if name in text and not (ROOT / name).exists():
                rep.outcome = "skipped"
                rep.longrepr = (str(item.path), item.location[1] or 0, "Skipped: " + _skip_reason([name]))
                break


@pytest.fixture
def untracked_file():
    """For a path known only inside the test (a parametrised study name):
    ``untracked_file("tests/references/X.txt")`` returns the absolute path,
    or skips the test naming the file when it is absent -- the same rule as
    the ``needs_file`` marker."""
    def get(path):
        missing = missing_files([path])
        if missing:
            pytest.skip(_skip_reason(missing))
        return ROOT / path
    return get


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow") or os.environ.get("AQUATOX_RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow: run with --runslow or AQUATOX_RUN_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
