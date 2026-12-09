"""P2: ``aquatox-py-calibrate`` crashed on import on Windows (``signal.SIGUSR1``
was read in a default argument of ``slurm.Deadline.install_signal_handlers``;
Windows has no SIGUSR1). Found by the package's clean-venv CI job on
windows-latest. The default is now read when the handlers are installed."""
import importlib
import signal
import sys

import pytest


def _reimport(monkeypatch):
    for name in ("aquatox.calibration.batch", "aquatox.calibration.slurm"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("aquatox.calibration.slurm"), importlib.import_module("aquatox.calibration.batch")


def test_batch_imports_on_a_platform_without_sigusr1(monkeypatch):
    if hasattr(signal, "SIGUSR1"):
        monkeypatch.delattr(signal, "SIGUSR1")
    slurm, batch = _reimport(monkeypatch)
    assert slurm.default_stop_signals() == (signal.SIGTERM,)
    assert callable(batch.main)
    with pytest.raises(SystemExit) as exc:
        batch.main(["--help"])
    assert exc.value.code == 0


def test_handlers_install_and_record_the_signal(monkeypatch):
    slurm, _ = _reimport(monkeypatch)
    installed = {}
    monkeypatch.setattr(signal, "signal", lambda s, h: installed.setdefault(s, h))
    d = slurm.Deadline(None, log=lambda msg: None)
    d.install_signal_handlers()
    assert set(installed) == set(slurm.default_stop_signals())
    installed[signal.SIGTERM](signal.SIGTERM, None)
    assert d.signalled == "SIGTERM"
