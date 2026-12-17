"""Run the course regression tests offline, without overwriting earlier results."""
import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

from run import ROOT, check_reference, run


def require_count(path, n):
    with path.open(encoding="utf-8", newline="") as src:
        total = sum(1 for _ in csv.DictReader(src))
    if total != n:
        raise RuntimeError(f"{path.name}: got {total} rows, expected {n}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="new directory for quick results and plan.csv")
    args = cli.parse_args()
    check_reference()
    out = (args.out or ROOT/"runs"/datetime.now().strftime("checks-%Y%m%d-%H%M%S-%f")).resolve()
    if out.exists():
        cli.error("Refusing to overwrite " + str(out))
    out.mkdir(parents=True)
    py = sys.executable
    run(py, "run.py", "--quick", "--hpcg", "--out", out/"quick")
    require_count(out/"quick"/"raw.csv", 306)
    require_count(out/"quick"/"summary.csv", 102)
    run(py, "explain.py", "--data", "inputs", "--out", out/"plan.csv")
    require_count(out/"plan.csv", 60)
    compiler = os.environ.get("CXX", "g++")
    flags = ["-O3", "-std=c++17", "-march=native", "-fopenmp", "-Isrc"]
    if os.name == "nt":
        flags.append("-static")
    for name, params in (("matrix_test", ["inputs"]), ("split_rows_test", ["inputs"]),
                         ("locality_test", [])):
        exe = ROOT/"build"/(name + (".exe" if os.name == "nt" else ""))
        run(compiler, *flags, "tests/"+name+".cpp", "-o", exe.relative_to(ROOT))
        run(exe, *params)
    run(py, "-m", "unittest", "discover", "-s", "tests", "-v")
    print("PASS: offline regression tests. Quick timings and plans:", out)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
