"""Packet R1.4: the readiness checks, on synthetic run directories written
by the runner's own ``_save`` (so the files are the runner's format)."""
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox import readiness as rd
from aquatox import scenarios as sc

ROOT = Path(__file__).resolve().parent.parent
PYH = (ROOT / "LakePyhajarviFinland.txt").as_posix()
START = datetime(2000, 1, 1)


def _row(t, i, m, tp, chl, o2, store, plim=0.4, nlim=0.8):
    season = 1.0 + 0.3 * math.sin(2 * math.pi * (t.timetuple().tm_yday - 100) / 365.0)
    return {"date": t, "TP_mg_l": tp * season, "TN_mg_l": 0.6, "chla_ug_l": chl * season,
            "O2_epi_mg_l": 9.0, "O2_bottom_mg_l": o2 - 2 * season, "PO4_mg_l": 0.002, "NO3_mg_l": 0.2,
            "NH4_mg_l": 0.02, "secchi_m": 2.0, "volume_m3": 1e8, "outflow_m3_d": 1e6,
            "sed_P_store_kg": store, "dominant_alga": "Diatoms1", "dominant_share": 0.6,
            "P_lim": plim, "N_lim": nlim, "stratified": False}


def make_set(tmp_path, toml_body, runs, years=10):
    """``runs``: (role, values, replicate, variant, f(t, i) -> row kwargs, organisms or None, budget)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    scen = tmp_path / "s.toml"
    scen.write_text(f'study = "{PYH}"\n' + toml_body)
    out = tmp_path / "set"
    plan = {"scenario": str(scen), "runs": [], "overrides": {}}
    end = sc.add_years(START, years)
    for k, (role, values, rep, variant, f, organisms, budget) in enumerate(runs):
        key = f"run{k:02d}"
        daily = []
        t, i = START, 0
        while t < end:
            daily.append(_row(t, i, **f(t, i)))
            t += timedelta(days=1)
            i += 1
        orgs = organisms(daily) if organisms else {"Diatoms1": {r["date"]: 1.0 for r in daily}}
        spec = sc.RunSpec(values, rep, None, None, variant)
        prov = {"version": "test", "window": [START.isoformat(), (end - timedelta(days=1)).isoformat()]}
        sc._save(out / "runs" / key, {None: sc.RunOutput(spec, daily, orgs, prov, budget)}, START)
        plan["runs"].append({"key": key, "role": role, **spec.describe()})
    (out / "plan.json").write_text(json.dumps(plan, default=str))
    return out


SWEEP = '[[driver]]\nwhat = "P_load"\nmultiplier = [0.5, 1.0, 1.5]\n'
GOOD_BUDGET = {"P": {"load_kg": 1000.0, "losses_kg": 900.0, "change_kg": 100.5, "layer1_kg": -0.2,
                     "created_kg": 0.0, "residual_kg": 0.3},
               "N": {"load_kg": 9000.0, "losses_kg": 8000.0, "change_kg": 1000.0, "layer1_kg": 0.0,
                     "created_kg": 0.0, "residual_kg": -5.0}}


def _healthy(m):
    return lambda t, i: {"m": m, "tp": 0.03 * m ** 0.8, "chl": 10.0 * m, "o2": 8.0 - m, "store": 5000.0}


def _status(checks):
    return {c.name: c.status for c in checks}


def test_a_sound_model_passes(tmp_path):
    runs = [("scenario" if m != 1.0 else "reference", {"P_load": m}, 0, "main", _healthy(m), None,
             GOOD_BUDGET if m == 1.0 else None) for m in (0.5, 1.0, 1.5)]
    runs += [(v, {"P_load": 1.0}, 0, v, _healthy(1.0), None, None) for v in ("init_low", "init_high")]
    d = make_set(tmp_path, SWEEP, runs)
    _, checks = rd.evaluate(d)
    st = _status(checks[None])
    assert st == {
        "transient": "pass", "trend": "pass", "sediment_store": "pass", "extinction": "pass",
        "mass_balance": "pass", "variability": "not_evaluated", "initial_state": "pass", "sign": "pass",
        "monotonicity": "pass", "elasticity": "pass", "response_time": "pass", "limitation": "pass",
        "pulse_recovery": "not_evaluated", "level_flow": "not_evaluated"}
    reasons = {c.name: c.reason for c in checks[None]}
    assert "0 years until" in reasons["transient"]
    assert "summer limiting nutrient x0.5: P" in reasons["limitation"]
    el = next(c for c in checks[None] if c.name == "elasticity")
    assert el.table[0]["TP_late"] == pytest.approx((0.5 ** 0.8 - 1) / -0.5, rel=1e-6)


def test_drift_wrong_sign_alternative_states_and_created_p_fail(tmp_path):
    def bad(m):       # TP rises 3 %/yr; chl falls with the P load; the store keeps growing
        return lambda t, i: {"m": m, "tp": 0.03 * m * (1.03 ** (i / 365.0)), "chl": 10.0 / m,
                             "o2": 8.0 - m, "store": 5000.0 * (1.02 ** (i / 365.0))}
    created = {"P": dict(GOOD_BUDGET["P"], created_kg=100.0), "N": GOOD_BUDGET["N"]}

    def dying(daily):
        return {"Diatoms1": {r["date"]: 1.0 for r in daily},
                "Daphnia": {r["date"]: (1.0 if k < 200 else 0.0) for k, r in enumerate(daily)}}
    runs = [("scenario" if m != 1.0 else "reference", {"P_load": m}, 0, "main", bad(m),
             dying, created if m == 1.0 else None) for m in (0.5, 1.0, 1.5)]
    runs += [("init_low", {"P_load": 1.0}, 0, "init_low", bad(1.0), None, None),
             ("init_high", {"P_load": 1.0}, 0, "init_high",
              lambda t, i: dict(bad(1.0)(t, i), tp=0.036 * (1.03 ** (i / 365.0))), None, None)]
    d = make_set(tmp_path, SWEEP, runs)
    _, checks = rd.evaluate(d)
    st = _status(checks[None])
    assert st["trend"] == "fail" and st["sediment_store"] == "fail"
    assert st["sign"] == "fail" and st["extinction"] == "fail" and st["mass_balance"] == "fail"
    assert st["initial_state"] == "fail"
    reasons = {c.name: c.reason for c in checks[None]}
    assert "possible alternative equilibria" in reasons["initial_state"]
    assert "Daphnia" in reasons["extinction"]
    assert "created" in reasons["mass_balance"]
    assert "chl-a down" in reasons["sign"]


def test_short_runs_are_not_evaluated_not_passed(tmp_path):
    runs = [("scenario" if m != 1.0 else "reference", {"P_load": m}, 0, "main", _healthy(m), None, None)
            for m in (0.8, 1.0)]
    runs += [(v, {"P_load": 1.0}, 0, v, (lambda k: lambda t, i: dict(_healthy(1.0)(t, i), tp=0.03 * k))(k),
              None, None) for v, k in (("init_low", 0.5), ("init_high", 2.0))]
    d = make_set(tmp_path, '[[driver]]\nwhat = "P_load"\nmultiplier = [0.8, 1.0]\n', runs, years=2)
    _, checks = rd.evaluate(d)
    st = _status(checks[None])
    for name in ("transient", "trend", "sediment_store", "response_time", "mass_balance",
                 "initial_state", "monotonicity", "variability"):
        assert st[name] == "not_evaluated", name
    sign = next(c for c in checks[None] if c.name == "sign")
    assert sign.status == "pass" and "second half" in sign.reason


def test_sign_needs_chlorophyll_above_the_threshold(tmp_path):
    def low(m):
        return lambda t, i: dict(_healthy(m)(t, i), chl=0.05 * m)
    runs = [("scenario" if m != 1.0 else "reference", {"P_load": m}, 0, "main", low(m), None, None)
            for m in (0.8, 1.0, 1.2)]
    d = make_set(tmp_path, '[[driver]]\nwhat = "P_load"\nmultiplier = [0.8, 1.0, 1.2]\n', runs, years=3)
    _, checks = rd.evaluate(d)
    sign = next(c for c in checks[None] if c.name == "sign")
    assert sign.status == "not_evaluated" and "chl-a not evaluated" in sign.reason


def test_a_reversal_along_the_sweep_fails(tmp_path):
    shape = {0.5: 0.02, 1.0: 0.03, 1.5: 0.025}
    runs = [("scenario" if m != 1.0 else "reference", {"P_load": m}, 0, "main",
             (lambda m: lambda t, i: dict(_healthy(m)(t, i), tp=shape[m]))(m), None, None)
            for m in (0.5, 1.0, 1.5)]
    d = make_set(tmp_path, SWEEP, runs, years=3)
    _, checks = rd.evaluate(d)
    mono = next(c for c in checks[None] if c.name == "monotonicity")
    assert mono.status == "fail" and "TP along P_load" in mono.reason


def test_pulse_recovery(tmp_path):
    body = ('[[driver]]\nwhat = "pulse"\nloads = { P = 5.0 }\nstart = 2001-07-01\ndays = 10\n')
    p0 = datetime(2001, 7, 1)

    def pulsed(decay):
        def f(t, i):
            kw = _healthy(1.0)(t, i)
            if t >= p0:
                kw["tp"] *= 1.0 + 2.0 * math.exp(-(t - p0).days / decay)
            return kw
        return f
    for decay, expect in ((20.0, "pass"), (1e6, "fail")):
        runs = [("reference", {"pulse": False}, 0, "main", _healthy(1.0), None, None),
                ("scenario", {"pulse": True}, 0, "main", pulsed(decay), None, None)]
        d = make_set(tmp_path / str(expect), body, runs, years=3)
        _, checks = rd.evaluate(d)
        c = next(c for c in checks[None] if c.name == "pulse_recovery")
        assert c.status == expect, c.reason
        if expect == "pass":
            tp = next(t for t in c.table if t["variable"] == "TP")
            assert tp["peak"] == pytest.approx(2.0, rel=0.01)
            # 2 exp(-k/20) <= 0.05 from k = 74, i.e. 64 days after the 10-day pulse
            assert 60 <= tp["days_to_recover_after_pulse"] <= 66


def test_thresholds_override_and_unknown_names(tmp_path):
    assert rd.thresholds({"trend_pass": 0.2})["trend_pass"] == 0.2
    with pytest.raises(ValueError, match="unknown threshold 'trend_pas' \\(did you mean 'trend_pass'\\?\\)"):
        rd.thresholds({"trend_pas": 0.2})
    p = tmp_path / "s.toml"
    p.write_text(f'study = "{PYH}"\n[thresholds]\nsign_min_chl = 2\n')
    with pytest.raises(sc.ScenarioError, match="did you mean 'sign_min_chla'"):
        sc.load(p)


def test_the_report_has_its_header_summary_figures_and_tables(tmp_path):
    runs = [("scenario" if m != 1.0 else "reference", {"P_load": m}, 0, "main", _healthy(m), None,
             GOOD_BUDGET if m == 1.0 else None) for m in (0.5, 1.0, 1.5)]
    d = make_set(tmp_path, SWEEP + '[thresholds]\ntrend_pass = 0.04\n', runs)
    out = rd.write_report(d)
    text = out.read_text()
    assert text.startswith("# Readiness report")
    for k in ("| study | `LakePyhajarviFinland.txt` |", "| mode | ", "| port version | test |",
              "| forcing | as_is |", "## Summary", "| [Sign of the load response]", "**Provisional defaults**",
              "| trend_pass | 0.04 (default 0.05) |"):
        assert k in text, k
    for name in rd.CHECKS:
        assert f"### {rd.TITLES[name]}" in text
    svgs = list((d / "report").glob("*.svg"))
    assert len(svgs) >= 10 and all(s.read_text().startswith("<svg") for s in svgs)
    assert (d / "report" / "sign.csv").exists()
    assert "![Sign of the load response](report/sign.svg)" in text


def test_forcing_noise_is_not_drift(tmp_path):
    # a settled lake whose years differ by +-10 % (resampled weather): no
    # transient beyond the start, no trend, and no failure from the noise
    import random
    rng = random.Random(5)
    year_factor = {y: 1.0 + 0.2 * (rng.random() - 0.5) for y in range(2000, 2030)}

    def noisy(m):
        return lambda t, i: dict(_healthy(m)(t, i), tp=0.03 * m * year_factor[t.year],
                                 chl=10.0 * m * year_factor[t.year])
    runs = [("scenario" if m != 1.0 else "reference", {"P_load": m}, 0, "main", noisy(m), None, None)
            for m in (0.5, 1.0, 1.5)]
    d = make_set(tmp_path, SWEEP, runs, years=20)
    _, checks = rd.evaluate(d)
    st = _status(checks[None])
    assert st["transient"] == "pass" and st["trend"] in ("pass", "not_evaluated"), st


def test_a_slowly_closing_initial_state_gap_warns(tmp_path):
    def start(k):       # the store's gap from the reference halves every 3 years
        return lambda t, i: dict(_healthy(1.0)(t, i), store=5000.0 * (1 + (k - 1) * 0.5 ** (i / 1095.0)))
    runs = [("reference", {"P_load": 1.0}, 0, "main", _healthy(1.0), None, None),
            ("scenario", {"P_load": 0.5}, 0, "main", _healthy(0.5), None, None),
            ("init_low", {"P_load": 1.0}, 0, "init_low", start(0.5), None, None),
            ("init_high", {"P_load": 1.0}, 0, "init_high", start(2.0), None, None)]
    d = make_set(tmp_path, '[[driver]]\nwhat = "P_load"\nmultiplier = [0.5, 1.0]\n', runs, years=12)
    _, checks = rd.evaluate(d)
    c = next(c for c in checks[None] if c.name == "initial_state")
    assert c.status == "warn" and "still converging" in c.reason, c.reason


def test_a_po4_load_sweep_drives_the_load_response_checks(tmp_path):
    sweep = '[[driver]]\nwhat = "PO4_load"\nmultiplier = [0.5, 1.0, 1.5]\n'
    runs = [("scenario" if m != 1.0 else "reference", {"PO4_load": m}, 0, "main", _healthy(m), None,
             GOOD_BUDGET if m == 1.0 else None) for m in (0.5, 1.0, 1.5)]
    runs += [(v, {"PO4_load": 1.0}, 0, v, _healthy(1.0), None, None) for v in ("init_low", "init_high")]
    _, checks = rd.evaluate(make_set(tmp_path, sweep, runs))
    st = _status(checks[None])
    assert st["sign"] == st["elasticity"] == st["response_time"] == "pass"
    sign = next(c for c in checks[None] if c.name == "sign")
    assert [row["PO4_load"] for row in sign.table] == [0.5, 1.0, 1.5]
