"""Run the full analysis in order and, with --check, confirm the results are reproduced.

    python run_all.py              gap exposure -> model (main) -> model (marginal electricity test)
    python run_all.py --check      as above, then compare every CSV in outputs/ with the committed version
    python run_all.py --routing    re-run the r5py routing first (Java 21, raw GTFS + OSM data, see README);
                                   this overwrites data/routing and may change results if the timetables differ
"""
import io
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [["gap_exposure.py"], ["shuttle_model.py"], ["shuttle_model.py", "--marginal"]]


def snapshot():
    return {f.relative_to(HERE): f.read_bytes() for f in sorted((HERE / "outputs").rglob("*.csv"))}


if __name__ == "__main__":
    check = "--check" in sys.argv
    before = snapshot() if check else {}
    for args in ([["routing.py"]] if "--routing" in sys.argv else []) + STEPS:
        t = time.time()
        print(f"=== {' '.join(args)}", flush=True)
        if subprocess.run([sys.executable, *args], cwd=HERE, stdout=subprocess.DEVNULL).returncode != 0:
            sys.exit(f"STOPPED: {' '.join(args)} failed. Later steps were not run.")
        print(f"    done in {time.time() - t:.0f} s", flush=True)
    print("All steps finished. Results: outputs/gap_cells, outputs/main, outputs/marginal")

    if check:
        import pandas as pd
        after, bad = snapshot(), 0
        for f, old in before.items():
            new = after.get(f)
            same = new is not None and pd.read_csv(io.BytesIO(old), dtype=str).equals(
                pd.read_csv(io.BytesIO(new), dtype=str))
            bad += not same
            if not same:
                print(f"DIFF {f}")
        print(f"Reproducibility check: {len(before)} CSV files compared, {bad} different.")
        sys.exit(1 if bad else 0)
