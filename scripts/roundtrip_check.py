"""Write-back round trip on an installed aquatox-py (used by CI's wheel job; run it from a folder that
holds the study but no ``aquatox`` source folder).

    python scripts/roundtrip_check.py ["Lake George NY.txt"]

1. Writing with no changes gives identical bytes.
2. One change (Phyto, Green's PMax x 1.25) changes exactly one line and reads back.
3. Running the written file equals running the original with the change in memory, series for series.
"""
import sys
from datetime import datetime
from pathlib import Path

import aquatox
from aquatox import evaluator as ev
from aquatox import parameter_vector as pv
from aquatox.core import Simulation
from aquatox.scenario_writer import write_scenario


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    src = Path(argv[0] if argv else "Lake George NY.txt")
    key = "plant:Phyto, Green:p_max"
    print("aquatox from", aquatox.__file__)
    write_scenario(src, "rt_same.txt", {})
    same = src.read_bytes() == Path("rt_same.txt").read_bytes()
    print("1. no-change write gives identical bytes:", same)
    old = pv.get_values(Simulation.load_scenario(str(src)), [key])[0]
    new = round(old * 1.25, 6)
    write_scenario(src, "rt_changed.txt", {key: new})
    back = pv.get_values(Simulation.load_scenario("rt_changed.txt"), [key])[0]
    diff = [i for i, (a, b) in enumerate(zip(src.read_bytes().splitlines(),
                                             Path("rt_changed.txt").read_bytes().splitlines())) if a != b]
    print(f"2. {key}: {old} -> written {new}, read back {back}; lines changed: {len(diff)}")
    window = (datetime(1971, 1, 1), datetime(1971, 3, 31))
    a = ev.evaluate(str(src), {key: new}, window=window)
    b = ev.evaluate("rt_changed.txt", {}, window=window)
    sa, sb = a.output.series, b.output.series
    same_run = a.ok and b.ok and sa.keys() == sb.keys() and all(sa[k] == sb[k] for k in sa)
    print(f"3. run of the written file equals the change in memory: {same_run} ({len(sa)} series)")
    return 0 if same and back == new and len(diff) == 1 and same_run else 1


if __name__ == "__main__":
    sys.exit(main())
