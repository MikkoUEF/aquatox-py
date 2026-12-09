"""Packet P2 addendum 5: ``--help`` names the command it was started as."""
import pytest

import main
from aquatox.calibration import batch


def _usage(fn, capsys):
    with pytest.raises(SystemExit) as exc:
        fn()
    assert exc.value.code == 0
    return capsys.readouterr().out.splitlines()[0]


def test_calibrate_console_script_and_python_m_name_themselves(capsys):
    assert _usage(lambda: batch.console_main(["--help"]), capsys).startswith("usage: aquatox-py-calibrate ")
    assert _usage(lambda: batch.main(["--help"]), capsys).startswith("usage: python -m aquatox.calibration.batch ")


def test_run_help_names_aquatox_py_run(capsys):
    assert _usage(lambda: main.main(["--help"], prog="aquatox-py run"), capsys).startswith("usage: aquatox-py run ")
