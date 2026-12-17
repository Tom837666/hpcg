"""Validate and time six CSR methods on a local Matrix Market file."""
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
import shutil
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("rows", "nnz", "avx2", "nnz_avx2", "adaptive", "split")
SOURCES = ("src/matrix.hpp", "src/kernels.hpp", "src/split_rows.hpp", "experiments/matrix_bench.cpp")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def compile_kernel(directory):
    cxx = os.environ.get("CXX", "g++")
    flags = ["-std=c++17", "-O3", "-march=native", "-fopenmp", "-Isrc"]
    if os.name == "nt":
        flags.append("-static")
    exe = directory / ("matrix_bench.exe" if os.name == "nt" else "matrix_bench")
    command = [cxx, *flags, SOURCES[-1], "-o", os.path.relpath(exe, ROOT)]
    subprocess.run(command, cwd=ROOT, check=True)
    return exe, dict(compiler=subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
                     flags=flags, sources={name: digest(ROOT/name) for name in SOURCES})


def summarize(text, threads):
    rows = list(csv.DictReader(io.StringIO(text)))
    expected = {(nt, m, i) for nt in threads for m in METHODS for i in range(1, 13)}
    keys = {(int(r["threads"]), r["method"], int(r["trial"])) for r in rows}
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("missing, unexpected or duplicate trials")
    shapes = {(int(r["rows"]), int(r["cols"]), int(r["nnz"])) for r in rows}
    if len(shapes) != 1:
        raise ValueError("inconsistent dimensions")
    n, cols, nnz = shapes.pop()
    if n <= 0 or cols <= 0 or nnz < 0:
        raise ValueError("invalid dimensions")
    for row in rows:
        if (int(row["batch"]) != 3 or not 0 < float(row["ms"]) < math.inf or
                not 0 <= float(row["max_abs_error"]) < math.inf):
            raise ValueError("invalid measurement")
    summary = []
    for nt in threads:
        groups = {m: [r for r in rows if int(r["threads"]) == nt and r["method"] == m]
                  for m in METHODS}
        times = {m: median(float(r["ms"]) for r in group) for m, group in groups.items()}
        for m, group in groups.items():
            summary.append(dict(rows=n, cols=cols, nnz=nnz, threads=nt, method=m,
                                median_ms=times[m], vs_rows=times["rows"]/times[m],
                                max_abs_error=max(float(r["max_abs_error"]) for r in group)))
    return rows, summary


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def benchmark(exe, build, matrix, vector, threads, out):
    if out.exists():
        raise ValueError(f"refusing to overwrite {out}")
    if not threads or min(threads) < 1 or len(set(threads)) != len(threads):
        raise ValueError("choose distinct positive thread counts")
    started = datetime.now().astimezone().isoformat()
    matrix_sha = digest(matrix)
    work = exe.parent
    vector_sha = None
    if vector is not None:
        shutil.copyfile(vector, work/"x.txt")
        vector_sha = digest(work/"x.txt")
    mode = "provided" if vector is not None else "generated"
    with matrix.open("rb") as stream:
        proc = subprocess.run([exe, mode, *map(str, threads)], cwd=work, stdin=stream,
                              capture_output=True, text=True)
    if proc.returncode:
        raise ValueError(proc.stderr.strip() or "matrix benchmark failed")
    if digest(matrix) != matrix_sha:
        raise ValueError("matrix changed during the run")
    raw, summary = summarize(proc.stdout, threads)
    with (work/"product.csv").open(encoding="ascii", newline="") as f:
        count = 0
        for count, row in enumerate(csv.DictReader(f), 1):
            if int(row["row"]) != count or not math.isfinite(float(row["y"])):
                raise ValueError("invalid output vector")
    if count != summary[0]["rows"]:
        raise ValueError("incomplete output vector")
    environment = dict(**build, started=started, platform=platform.platform(), cpu=platform.processor(),
                       matrix_sha256=matrix_sha, vector_sha256=vector_sha, vector_mode=mode,
                       threads=threads, product_method="adaptive", product_threads=threads[0])
    out.mkdir(parents=True, exist_ok=False)
    write_table(out/"raw.csv", raw)
    write_table(out/"summary.csv", summary)
    shutil.copyfile(work/"product.csv", out/"product.csv")
    (out/"environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--vector", type=Path, help="text file with one finite value per column")
    parser.add_argument("--threads", type=int, nargs="+", default=[1])
    parser.add_argument("--out", type=Path, help="new directory for the product, timings and metadata")
    args = parser.parse_args()
    out = args.out or ROOT/"runs"/datetime.now().strftime("matrix-%Y%m%d-%H%M%S-%f")
    if out.exists():
        parser.error(f"refusing to overwrite {out}")
    if not args.matrix.is_file() or (args.vector is not None and not args.vector.is_file()):
        parser.error("the matrix and optional vector must be local files")
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads):
        parser.error("choose distinct positive thread counts")
    try:
        (ROOT/"build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"build") as tmp:
            exe, build = compile_kernel(Path(tmp))
            results = benchmark(exe, build, args.matrix, args.vector, args.threads, out)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    first = results[0]
    print(f"PASS: {first['rows']} x {first['cols']}, {first['nnz']} stored entries")
    print("Threads  Method      Median (ms)  vs rows    Max abs. error")
    for r in results:
        print(f"{r['threads']:7d}  {r['method']:<10}  {r['median_ms']:10.6f}  "
              f"{r['vs_rows']:6.3f}x    {r['max_abs_error']:.3e}")
    print("Results:", out)


if __name__ == "__main__":
    main()
