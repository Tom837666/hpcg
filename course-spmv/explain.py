"""Inspect production-size SpMV plans offline, without collecting timings."""
import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
THREADS = (1, 2, 4, 6, 12)


def inspect(data):
    if data is not None:
        # SHA-256 verification only. Never download or replace a missing input.
        subprocess.run([sys.executable, "scripts/fetch_matrices.py", str(data), "--verify-only"],
                       cwd=ROOT, check=True)
    compiler = os.environ.get("CXX", "g++")
    if not shutil.which(compiler):
        raise RuntimeError("Add g++ with OpenMP to PATH or set CXX.")
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    exe = build / ("plan_stats.exe" if os.name == "nt" else "plan_stats")
    flags = ["-O3", "-std=c++17", "-march=native", "-fopenmp", "-Isrc"]
    if os.name == "nt":
        flags.append("-static")
    subprocess.run([compiler, *flags, "src/plan_stats.cpp", "-o", exe.relative_to(ROOT)],
                   cwd=ROOT, check=True)
    # Relative filenames also work with narrow C++ streams under non-ASCII Windows paths.
    cmd = [exe] if data is None else [exe, "."]
    return subprocess.check_output(cmd, cwd=data or ROOT, text=True, encoding="ascii")


def check_grid(text, real_inputs):
    names = {f"{s}_{k}" for k in (4, 12, 24) for s in ("uniform", "shuffled", "clustered")}
    names.add("stencil27")
    if real_inputs:
        names.update(("mac_econ_fwd500", "email-EuAll"))
    expected = {(name, t) for name in names for t in THREADS}
    rows = list(csv.DictReader(text.splitlines()))
    seen = {(r["matrix"], int(r["threads"])) for r in rows}
    if len(rows) != len(expected) or seen != expected:
        raise ValueError("Incomplete, duplicate or unexpected plan rows")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="include both original .mtx files from this directory")
    parser.add_argument("--out", type=Path, help="new CSV path (default: runs/plan-<timestamp>.csv)")
    args = parser.parse_args()
    default = ROOT / "runs" / datetime.now().strftime("plan-%Y%m%d-%H%M%S-%f.csv")
    out = (args.out or default).resolve()
    if out.exists():
        parser.error(f"Refusing to overwrite {out}")
    data = args.data.resolve() if args.data else None
    if data is not None and not data.is_dir():
        parser.error(f"Expected a directory with both .mtx files: {data}")
    try:
        text = inspect(data)
        rows = check_grid(text, data is not None)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="ascii", newline="") as stream:
            stream.write(text)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print("Matrix             initial -> adaptive rho   panel rows / total rows (6 threads)")
    for r in rows:
        if r["threads"] == "6":
            shared = int(r["panel16_rows"]) + int(r["panel4_rows"])
            print(f'{r["matrix"]:<18} {float(r["initial_rho"]):7.3f} -> {float(r["adaptive_rho"]):6.3f}'
                  f'         {shared:6d} / {r["rows"]}')
    print(f"PASS: {len(rows)} plans. CSV: {out}")


if __name__ == "__main__":
    main()
