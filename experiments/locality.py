"""Compare equivalent SpMV operands before and after a random column relabeling."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("src/kernels.hpp", "src/matrix.hpp", "src/locality.hpp", "experiments/locality.cpp")
METHODS = ("rows", "avx2")
LAYOUTS = ("local", "permuted")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def analyze(rows, sizes, teams, seeds):
    expected = set(itertools.product(sizes, teams, seeds, METHODS, LAYOUTS))
    timings, slots = defaultdict(list), defaultdict(list)
    positions, blocks = set(), {}
    for row in rows:
        n, nt, seed, trial, slot = (int(row[k]) for k in ("rows", "threads", "seed", "trial", "slot"))
        method, layout = row["method"], row["layout"]
        key = (n, nt, seed, method, layout)
        require(key in expected, f"unexpected configuration {key}")
        position = (n, nt, seed, trial, slot)
        require(1 <= trial <= 16 and 1 <= slot <= 4 and position not in positions, "invalid time slot")
        positions.add(position)
        ms = float(row["ms"])
        require(0 < ms < math.inf and int(row["batch"]) == 3, "invalid timing")
        require(int(row["nnz"]) == n*12 and int(row["window_rows"]) == 256, "changed input")
        windows, count = int(row["windows"]), int(row["blocks"])
        full, tail = divmod(n, 256)
        available = (n+7)//8
        upper = full * min(256*12, available) + min(tail*12, available)
        require(windows == (n+255)//256 and windows <= count <= upper, "invalid block count")
        # Original layout is independent of the seed. Neither plan nor team
        # size changes the set of referenced blocks in a window.
        label = (n, seed if layout == "permuted" else None)
        require(blocks.setdefault(label, count) == count, "inconsistent footprint")
        slots[key].append(slot)
        timings[key].append((trial, ms))
    require(set(timings) == expected, "incomplete configuration grid")
    times = {}
    for key, records in timings.items():
        require(sorted(t for t, _ in records) == list(range(1, 17)), "incomplete trial grid")
        require(Counter(slots[key]) == {s: 4 for s in range(1, 5)}, "unbalanced execution order")
        times[key] = median(ms for _, ms in records)

    results = []
    for n, nt, method in itertools.product(sizes, teams, METHODS):
        ratios = [times[n, nt, s, method, "permuted"]/times[n, nt, s, method, "local"] for s in seeds]
        windows = (n+255)//256
        local = blocks[n, None]/windows
        permuted = median(blocks[n, s] for s in seeds)/windows
        require(all(0 < r < math.inf for r in ratios), "invalid ratio")
        results.append(dict(rows=n, x_KiB=n*8/1024, threads=nt, method=method,
                            local_blocks_per_window=local, permuted_blocks_per_window=permuted,
                            footprint_ratio=permuted/local, seeds=len(seeds),
                            local_wins=sum(r > 1 for r in ratios), median_permuted_vs_local=median(ratios),
                            min_ratio=min(ratios), max_ratio=max(ratios)))
    return results


def write_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=int, nargs="+", default=[4096, 32768, 240000])
    cli.add_argument("--threads", type=int, nargs="+", default=[1])
    cli.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    cli.add_argument("--out", type=Path, help="new directory for raw data and summaries")
    args = cli.parse_args()
    for values in (args.rows, args.threads, args.seeds):
        if len(set(values)) != len(values) or not all(1 <= v < 2**31 for v in values):
            cli.error("use distinct positive 32-bit integers for each option")
    if not all(2048 <= n <= 1048576 and n%4 == 0 for n in args.rows):
        cli.error("use multiples of four from 2048 to 1048576 rows")
    now = datetime.now().astimezone()
    out = args.out or ROOT/"runs"/now.strftime("locality-%Y%m%d-%H%M%S-%f")
    if out.exists():
        cli.error(f"refusing to overwrite {out}")
    flags = ["-O3", "-std=c++17", "-march=native", "-fopenmp", "-Isrc"]
    if os.name == "nt":
        flags.append("-static")
    cxx = os.environ.get("CXX", "g++")
    raw = []
    try:
        meta = dict(started=now.isoformat(), platform=platform.platform(), cpu=platform.processor(),
                    compiler=subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
                    flags=flags, rows=args.rows, threads=args.threads, seeds=args.seeds,
                    sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES})
        (ROOT/"build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"build") as tmp:
            exe = Path(tmp)/("locality.exe" if os.name == "nt" else "locality")
            subprocess.run([cxx, *flags, SOURCES[-1], "-o", exe.relative_to(ROOT)], cwd=ROOT, check=True)
            for i, seed in enumerate(args.seeds):
                order = args.threads if i%2 == 0 else args.threads[::-1]
                for nt in order:
                    run = subprocess.run([exe, str(nt), str(seed), *map(str, args.rows)],
                                         cwd=ROOT, text=True, capture_output=True)
                    if run.returncode:
                        cli.error(run.stderr.strip() or "locality benchmark failed")
                    raw.extend(csv.DictReader(io.StringIO(run.stdout)))
                print(f"Seed {seed} passed operand, reference and bitwise checks", flush=True)
        results = analyze(raw, args.rows, args.threads, args.seeds)
        out.mkdir(parents=True, exist_ok=False)
        write_csv(out/"raw.csv", raw)
        write_csv(out/"summary.csv", results)
        (out/"environment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    print("    Rows  T  Method  Block ratio  Permuted/local time")
    for r in results:
        print(f"{r['rows']:8} {r['threads']:2}  {r['method']:<6}  {r['footprint_ratio']:10.3f}x"
              f"  {r['median_permuted_vs_local']:10.3f}x")
    print("Results:", out)


if __name__ == "__main__":
    main()
