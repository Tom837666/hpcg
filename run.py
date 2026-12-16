"""One command for compilation, verification, measurement and summary (Python 3.9+)."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
REV = "114602d458d1034faa52b71e4c15aba9b3a17698"
UPSTREAM = "https://github.com/hpcg-benchmark/hpcg.git"


def run(*cmd, output=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    if output is None:
        subprocess.run(cmd, check=True, cwd=ROOT)
    else:
        with output.open("wb") as stream:
            subprocess.run(cmd, check=True, cwd=ROOT, stdout=stream)


def capture(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--quick", action="store_true", help="offline kernel tests and small cases only")
    cli.add_argument("--hpcg", action="store_true", help="also compile the pinned upstream reference")
    cli.add_argument("--out", type=Path, help="new results directory (must not already exist)")
    cli.add_argument("--data", type=Path, default=ROOT/"data")
    args = cli.parse_args()
    out = (args.out or ROOT/"runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    data = args.data.resolve()
    compiler = os.environ.get("CXX", "g++")
    if not shutil.which(compiler):
        cli.error("Set CXX to the full path of g++ or add its bin directory to PATH.")
    flags = ["-O3", "-std=c++17", "-march=native", "-fopenmp", "-Isrc"]
    if os.name == "nt":
        flags.append("-static")
    BUILD.mkdir(exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    version = capture(compiler, "--version").splitlines()[0]
    commit = capture("git", "rev-parse", "HEAD") if (ROOT/".git").exists() else "unversioned"
    info = dict(started=datetime.now().astimezone().isoformat(), compiler=version,
                flags=flags, system=platform.platform(), cpu=platform.processor(),
                logical_cores=os.cpu_count(), command_args=dict(quick=args.quick, hpcg=args.hpcg),
                core_revision=commit, upstream=REV if args.hpcg else None,
                python=platform.python_version(), omp={k:v for k,v in os.environ.items()
                    if k in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY","OMP_THREAD_LIMIT")})
    (out/"environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    def build(name, source, extra=()):
        exe = BUILD/(name+(".exe" if os.name=="nt" else ""))
        run(compiler, *flags, source, *extra, "-o", exe)
        return exe

    test = build("kernel_test","tests/kernel_test.cpp")
    run(test, output=out/"kernel_tests.txt")
    if not args.quick:
        run(sys.executable, "scripts/fetch_matrices.py", data, output=out/"inputs.txt")
        run(build("matrix_test","tests/matrix_test.cpp"), data, output=out/"matrix_tests.txt")
    extra = []
    if args.hpcg:
        ref = BUILD/"hpcg"
        if not ref.exists():
            run("git","clone","--quiet","--no-checkout",UPSTREAM,ref)
            run("git","-C",ref,"checkout","--quiet","--detach",REV)
        if capture("git","-C",ref,"rev-parse","HEAD")!=REV or capture("git","-C",ref,"status","--porcelain"):
            raise RuntimeError("Use a clean pinned HPCG checkout under build/hpcg.")
        extra=["-DWITH_HPCG","-DHPCG_NO_MPI","-I"+str(ref/"src"),ref/"src/ComputeSPMV_ref.cpp"]
    bench = build("bench","src/bench.cpp",extra)
    if not args.quick:
        cal = build("calibrate","src/calibrate.cpp")
        run(cal, output=out/"calibration.csv")
        time.sleep(1)
    run(bench, "--quick" if args.quick else data, output=out/"raw.csv")
    run(sys.executable,"scripts/summarize.py",out)
    print("Results:", out)


if __name__ == "__main__":
    main()
