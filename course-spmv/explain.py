"""Evaluate the actual six-thread partition and the selected vector paths, without timing."""
from datetime import datetime
from pathlib import Path
import argparse
import csv
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="a new CSV file (defaults to runs/plan-<time>.csv)")
    args = parser.parse_args()
    out = (args.out or ROOT/"runs"/datetime.now().strftime("plan-%Y%m%d-%H%M%S-%f.csv")).resolve()
    if out.exists():
        parser.error("Refusing to overwrite " + str(out))
    compiler = os.environ.get("CXX", "g++")
    if not shutil.which(compiler):
        parser.error("Put a C++17 g++ compiler with OpenMP on PATH or set CXX.")
    subprocess.run([sys.executable, "scripts/fetch_matrices.py", "inputs", "--verify-only"],
                   cwd=ROOT, check=True)
    build = ROOT/"build"
    build.mkdir(exist_ok=True)
    exe = build/("plan_stats.exe" if os.name == "nt" else "plan_stats")
    flags = ["-O3", "-std=c++17", "-fopenmp", "-march=native", "-Isrc"]
    if os.name == "nt":
        flags.append("-static")
    subprocess.run([compiler, *flags, "src/plan_stats.cpp", "-o", exe.relative_to(ROOT)], cwd=ROOT, check=True)
    result = subprocess.check_output([exe, "inputs"], cwd=ROOT).decode("ascii").replace("\r\n", "\n")
    rows = list(csv.DictReader(result.splitlines()))
    cases = {(r["matrix"],int(r["threads"])) for r in rows}
    matrices = {r["matrix"] for r in rows}
    if len(rows)!=60 or len(matrices)!=12 or cases!={(m,t) for m in matrices for t in (1,2,4,6,12)}:
        raise ValueError("Missing or duplicate plan rows")
    print("Matrix             initial -> adaptive rho   panel rows / total rows (6 threads)")
    for r in rows:
        if r["threads"] == "6":
            shared = int(r["panel16_rows"]) + int(r["panel4_rows"])
            print(f'{r["matrix"]:<18} {float(r["initial_rho"]):7.3f} -> {float(r["adaptive_rho"]):6.3f}'
                  f'         {shared:6d} / {r["rows"]}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8", newline="") as stream:
        stream.write(result)
    print("PASS: 60 plans. CSV:", out)


if __name__ == "__main__":
    main()
