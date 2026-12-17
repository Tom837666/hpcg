"""Run a separate SpMV planning experiment, or verify its archived samples offline."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from analyze import render, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import preflight
from run import capture
from scripts.fetch_matrices import MATRICES

SOURCES = ("studies/reuse/bench.cpp", "studies/reuse/experiment.hpp", "studies/reuse/team.hpp",
           "studies/reuse/study.py", "studies/reuse/analyze.py", "src/kernels.hpp", "src/matrix.hpp")
INPUTS = {name: sha for _, name, _, sha in MATRICES}
OPTIONS = ["-O3", "-std=c++17", "-march=native", "-fopenmp", "-Isrc"]


def sources():
    return {s: hashlib.sha256((ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for s in SOURCES}


def placement(value):
    if value == "auto":
        return value
    ids = value.split(",")
    if (len(ids) != 6 or not all(x.isascii() and x.isdecimal() for x in ids)
            or len(set(map(int, ids))) != 6):
        raise argparse.ArgumentTypeError("use auto or six distinct nonnegative CPU IDs")
    return ",".join(map(str, map(int, ids)))


def run(mode, cpus, target):
    if target.exists():
        raise FileExistsError("Refusing to overwrite " + str(target))
    preflight.check()
    compiler = os.environ.get("CXX", "g++")
    flags = OPTIONS + (["-static"] if os.name == "nt" else [])
    meta = dict(mode=mode, threads=6, cpus=cpus, input_sha256=INPUTS, source_sha256=sources(),
                core_revision=capture("git", "rev-parse", "HEAD"),
                modified=bool(capture("git", "status", "--porcelain", "--", ".")),
                compiler=capture(compiler, "--version").splitlines()[0], flags=flags,
                platform=platform.platform(), cpu=platform.processor(), logical_cpus=os.cpu_count(),
                python=platform.python_version(), warmups=3, trials=10, calls=[1, 10, 50],
                omp={k: os.environ[k] for k in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
                     "OMP_THREAD_LIMIT", "GOMP_CPU_AFFINITY") if k in os.environ})
    with tempfile.TemporaryDirectory(prefix="spmv-reuse-") as tmp:
        exe = Path(tmp) / ("bench.exe" if os.name == "nt" else "bench")
        subprocess.run([compiler, *flags, "studies/reuse/bench.cpp", "-o", str(exe)],
                       cwd=ROOT, check=True)
        target.mkdir(parents=True, exist_ok=False)
        meta["started"] = datetime.now().astimezone().isoformat()
        with (target / "raw.csv").open("xb") as raw:
            subprocess.run([str(exe), mode, cpus], cwd=ROOT, stdout=raw, check=True)
        meta["finished"] = datetime.now().astimezone().isoformat()
    require(meta["source_sha256"] == sources(), "source changed during the measurement")
    text = render(target, mode)
    (target / "summary.csv").write_bytes(text.encode())
    (target / "environment.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())


def verify(target):
    env = json.loads((target / "environment.json").read_text(encoding="utf-8"))
    require(env["threads"] == 6 and env["warmups"] == 3 and env["trials"] == 10
            and env["calls"] == [1, 10, 50], "measurement parameters")
    require(env["flags"] in (OPTIONS, OPTIONS + ["-static"]), "unexpected compiler options")
    require(placement(env["cpus"]) == env["cpus"], "CPU IDs")
    require(env["input_sha256"] == INPUTS and env["source_sha256"] == sources(), "input or code hashes")
    require(datetime.fromisoformat(env["started"]) <= datetime.fromisoformat(env["finished"]), "clock")
    text = render(target, env["mode"])
    require(text == (target / "summary.csv").read_text(encoding="utf-8"), "summary differs from raw times")
    groups = len(text.splitlines()) - 1
    print(f"PASS  {groups * 50:,} timings, {groups} paired comparisons. {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="four small cases")
    mode.add_argument("--full", action="store_true", help="forty synthetic and three fixed cases")
    mode.add_argument("--verify", type=Path, help="read-only check of a previous run")
    parser.add_argument("--cpus", type=placement, default="auto", help="e.g. 0,2,4,6,8,10 if appropriate")
    parser.add_argument("--out", type=Path, help="new folder, defaults to a timestamp under runs")
    args = parser.parse_args()
    if args.verify:
        if args.out or args.cpus != "auto":
            parser.error("--verify does not run measurements")
        return verify(args.verify.resolve())
    target = (args.out or ROOT / "runs" / datetime.now().strftime("reuse-%Y%m%d-%H%M%S-%f")).resolve()
    run("quick" if args.quick else "full", args.cpus, target)
    verify(target)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.CalledProcessError,
            argparse.ArgumentTypeError) as exc:
        sys.exit("Study failed. " + str(exc))
