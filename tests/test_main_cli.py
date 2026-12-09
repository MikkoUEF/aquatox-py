"""Packet R1.7: main.py's defaults and messages for the common mistakes."""
import shutil
from pathlib import Path

import pytest

import main as cli

ROOT = Path(__file__).resolve().parent.parent
PYH = "LakePyhajarviFinland.txt"


@pytest.fixture
def study(tmp_path):
    dst = tmp_path / PYH
    shutil.copy(ROOT / PYH, dst)
    return dst


def test_without_an_output_option_the_series_go_next_to_the_study(study, capsys):
    assert cli.main(["-i", str(study), "--start", "1.1.1992", "--end", "5.1.1992"]) == 0
    out = study.with_name("LakePyhajarviFinland_series.csv")
    assert out.exists()
    lines = out.read_text().splitlines()
    assert lines[0] == "# model_mode: aquatox"
    header = lines[1].split(";")
    tp = header.index(next(h for h in header if "phosphorus_total" in h))
    assert all(row.split(";")[tp] for row in lines[2:])          # the targets are filled now
    assert str(out) in capsys.readouterr().out


@pytest.mark.parametrize("raw", ["15.1.1992", "15/01/1992", "1992-01-15", "15.1.1992 0:00", "1992-01-15T00:00"])
def test_windows_and_iso_dates(raw):
    assert cli._parse_date(raw).strftime("%Y-%m-%d") == "1992-01-15"


@pytest.mark.parametrize("argv, message", [
    (["--start", "01/15/1992"], "looks like month/day/year (a US Windows locale); write day.month.year, 15.1.1992"),
    (["--start", "January 1992"], "not understood"),
    (["--start", "1.1.1990"], "before the study period (01.01.1992 - 30.12.1993)"),
    (["--end", "1.1.1995"], "after the study period (01.01.1992 - 30.12.1993); add --extend"),
    (["--start", "5.1.1992", "--end", "1.1.1992"], "is after the end"),
    (["--mode", "fast"], "unknown mode 'fast': use aquatox or corrected"),
])
def test_clear_messages_without_a_traceback(study, capsys, argv, message):
    assert cli.main(["-i", str(study)] + argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err and "Traceback" not in err


def test_a_missing_study_is_named_with_a_suggestion(study, capsys):
    assert cli.main(["-i", str(study.with_name("LakePyhajarviFinland_.txt"))]) == 2
    err = capsys.readouterr().err
    assert "study file not found" in err and "did you mean" in err and PYH in err


def test_mode_is_case_insensitive(study):
    assert cli.main(["-i", str(study), "--start", "1.1.1992", "--end", "2.1.1992", "--mode", "Corrected"]) == 0
    assert study.with_name("LakePyhajarviFinland_series.csv").read_text().startswith("# model_mode: corrected")


# ---------------------------------------------------------------------------
# Packet R2 A1: --scale-load, --compare-observations, --budget, --progress
# ---------------------------------------------------------------------------


def _budget_line(out: str, nut: str) -> dict:
    line = next(x for x in out.splitlines() if x.startswith(f"{nut} budget, kg:"))
    parts = dict(p.strip().split(" ", 1) for p in line.split(":", 1)[1].split(","))
    return {k: float(v) for k, v in parts.items()}


def test_scale_load_scales_the_p_load_exactly_and_records_it(study, capsys):
    argv = ["-i", str(study), "--end", "31.1.1992", "--budget"]
    assert cli.main(argv) == 0
    base = _budget_line(capsys.readouterr().out, "P")
    assert cli.main(argv + ["--scale-load", "P=0.8"]) == 0
    out = capsys.readouterr().out
    scaled = _budget_line(out, "P")
    assert scaled["load"] == pytest.approx(0.8 * base["load"], rel=2e-6)   # printed to 6 digits
    variant = study.with_name("LakePyhajarviFinland_P0.8.txt")
    assert variant.exists() and str(variant) in out
    lines = study.with_name("LakePyhajarviFinland_P0.8_series.csv").read_text().splitlines()
    assert lines[1] == "# scale_load: P=0.8"
    # only loading values changed; the original is untouched
    a, b = study.read_bytes().splitlines(), variant.read_bytes().splitlines()
    assert len(a) == len(b)
    changed = [y for x, y in zip(a, b) if x != y]
    assert changed and all(b"ConstLoad" in y or b"Time Series Loadings" in y for y in changed)


def test_scale_load_n_only_leaves_the_p_load(study, capsys):
    argv = ["-i", str(study), "--end", "10.1.1992", "--budget"]
    assert cli.main(argv) == 0
    base = capsys.readouterr().out
    assert cli.main(argv + ["--scale-load", "N=0.5,P=1"]) == 0
    out = capsys.readouterr().out
    assert _budget_line(out, "P")["load"] == _budget_line(base, "P")["load"]
    assert _budget_line(out, "N")["load"] < _budget_line(base, "N")["load"]


def test_budget_columns_are_windows_named_and_close(study, capsys):
    assert cli.main(["-i", str(study), "--end", "31.1.1992", "--budget"]) == 0
    p = _budget_line(capsys.readouterr().out, "P")
    lines = study.with_name("LakePyhajarviFinland_series.csv").read_text().splitlines()
    header = lines[1].split(";")
    for col in ("P Tot. Mass", "P Tot. Load", "P Tot. Loss", "P Burial", "P Loss Fishing", "P Loss EmergeI",
                "P Created (port)", "P MB Test", "N Tot. Mass", "N MB Test", "N Loss Denitrif."):
        assert col in header

    def col(name, row):
        return float(row.split(";")[header.index(name)].replace(",", "."))
    first, last = lines[2], lines[-1]
    assert col("P Tot. Load", first) == 0.0
    # the last row is the start of 31.1: 30 days of the 31-day budget
    assert 0.9 * p["load"] < col("P Tot. Load", last) < p["load"]
    # the optional Finnish study has no diagenesis bed: MB Test is constant up to the residual
    assert abs(col("P MB Test", last) - col("P MB Test", first)) < 1.0


def test_progress_prints_one_line_per_month(study, capsys):
    assert cli.main(["-i", str(study), "--end", "15.3.1992", "--progress"]) == 0
    err = [x for x in capsys.readouterr().err.splitlines() if x.startswith("progress:")]
    assert [x.split()[1] for x in err] == ["1992-01-01", "1992-02-01", "1992-03-01"]


@pytest.mark.parametrize("argv, message", [
    (["--scale-load", "P0.8"], "write P=0.8, PO4=0.8 or P=0.8,N=1.0"),
    (["--scale-load", "K=2"], "write P=0.8, PO4=0.8 or P=0.8,N=1.0"),
    (["--scale-load", "P=-1"], "0 or more"),
    (["--season", "winter"], "use all, summer, jja, mjjaso"),
    (["--compare-observations", "nothere.csv", "--end", "2.1.1992"], "observation file not found"),
])
def test_r2_options_clear_messages(study, capsys, argv, message):
    assert cli.main(["-i", str(study)] + argv) == 2
    assert message in capsys.readouterr().err
