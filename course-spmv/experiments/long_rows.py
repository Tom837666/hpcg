"""Run the controlled long-row experiment and aggregate within-round speedups."""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (0, 10, 25, 50, 90)


def read_round(text, threads):
    rows = list(csv.DictReader(io.StringIO(text)))
    expected = {(p, t) for p in LEVELS for t in range(1, 21)}
    if len(rows) != len(expected) or {(int(r["heavy_percent"]), int(r["trial"])) for r in rows} != expected:
        raise ValueError("incomplete or duplicate measurement grid")
    for r in rows:
        if int(r["threads"]) != threads or int(r["batch"]) != 3:
            raise ValueError("wrong team or batch size")
        if not all(0 < float(r[k]) < math.inf for k in ("whole_ms", "split_ms")):
            raise ValueError("invalid time")
    return rows


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads", type=int, nargs="+", default=[6])
    cli.add_argument("--rounds", type=int, default=7)
    cli.add_argument("--out", type=Path, help="new directory for the measurements")
    args = cli.parse_args()
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads) or args.rounds < 1:
        cli.error("use distinct positive thread counts and a positive number of rounds")
    now = datetime.now().astimezone()
    out = args.out or ROOT / "runs" / now.strftime("long-rows-%Y%m%d-%H%M%S-%f")
    if out.exists():
        cli.error(f"refusing to overwrite {out}")
    cxx = os.environ.get("CXX", "g++")
    flags = ["-O3", "-std=c++17", "-march=native", "-fopenmp", "-Isrc"]
    if os.name == "nt":
        flags.append("-static")
    files = ("src/kernels.hpp", "src/matrix.hpp", "src/split_rows.hpp", "experiments/long_rows.cpp")
    meta = dict(started=now.isoformat(), system=platform.platform(), cpu=platform.processor(),
                compiler=subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
                flags=flags, rounds=args.rounds, order=[],
                sha256={s: hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in files})
    rows, results = [], []
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as build:
        exe = Path(build) / ("long_rows.exe" if os.name == "nt" else "long_rows")
        subprocess.run([cxx, *flags, files[-1], "-o", exe.relative_to(ROOT)], cwd=ROOT, check=True)
        for i in range(args.rounds):
            start = i % len(args.threads)
            order = args.threads[start:] + args.threads[:start]
            if i % 2:
                order.reverse()
            meta["order"].append(order)
            for nt in order:
                run = subprocess.run([exe, str(nt)], capture_output=True, text=True)
                if run.returncode:
                    cli.error(run.stderr.strip() or f"long_rows failed for {nt} threads")
                rows.extend(dict(round=i+1, **r) for r in read_round(run.stdout, nt))
            print(f"Round {i+1}/{args.rounds} complete", flush=True)

    for nt in args.threads:
        for percent in LEVELS:
            group = [r for r in rows if int(r["threads"]) == nt and int(r["heavy_percent"]) == percent]
            ratios = []
            for i in range(1, args.rounds+1):
                trial = [r for r in group if r["round"] == i]
                base, split = (median(float(r[k]) for r in trial) for k in ("whole_ms", "split_ms"))
                ratios.append(base/split)
            results.append(dict(threads=nt, heavy_percent=percent, rounds=len(ratios),
                                wins=sum(x > 1 for x in ratios), median_speedup=median(ratios),
                                min_speedup=min(ratios), max_speedup=max(ratios)))
            label = f"{percent}%" if percent else "uniform"
            print(f"{nt:3d} threads  {label:>7}  {median(ratios):.3f}x  "
                  f"[{min(ratios):.3f}, {max(ratios):.3f}]")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "raw.csv", rows)
    write_csv(out / "summary.csv", results)
    (out / "environment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Results:", out)


if __name__ == "__main__":
    main()
