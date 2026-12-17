"""Offline build, verification, measurement and summary for the course/spmv branch."""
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
REFERENCE_TREE = "86497367f54e6eea035d03179882dac56b741837"  # 114602d:src


def run(*cmd, output=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    if output is None:
        subprocess.run(cmd, check=True, cwd=ROOT)
    else:
        with output.open("wb") as stream:
            subprocess.run(cmd, check=True, cwd=ROOT, stdout=stream)


def capture(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def check_reference():
    """Require the exact upstream src/ tree, including all reference headers."""
    if not (ROOT.parent / ".git").exists() or not shutil.which("git"):
        raise RuntimeError("Run --hpcg in a Git clone of the course/spmv branch.")
    git = ("git", "-C", ROOT.parent)
    if capture(*git, "rev-parse", "HEAD:src") != REFERENCE_TREE:
        raise RuntimeError("HPCG src/ differs from the pinned reference tree at " + REV)
    if capture(*git, "status", "--porcelain", "--untracked-files=all", "--", "src"):
        raise RuntimeError("Review changes in the reference src/ directory before testing.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--quick", action="store_true", help="offline kernel tests and small cases only")
    cli.add_argument("--hpcg", action="store_true", help="also compile the pinned upstream reference")
    cli.add_argument("--out", type=Path, help="new results directory (must not already exist)")
    cli.add_argument("--data", type=Path, default=ROOT/"inputs",
                     help="directory with the two pinned .mtx files (no downloads)")
    args = cli.parse_args()
    out = (args.out or ROOT/"runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    data = args.data.resolve()
    compiler = os.environ.get("CXX", "g++")
    if not shutil.which(compiler):
        cli.error("Set CXX to the full path of g++ or add its bin directory to PATH.")
    if args.hpcg:
        check_reference()
    if not args.quick and not data.is_dir():
        cli.error("The two original .mtx files are required in --data or course-spmv/inputs.")
    flags = ["-O3", "-std=c++17", "-march=native", "-fopenmp", "-Isrc"]
    if os.name == "nt":
        flags.append("-static")
    BUILD.mkdir(exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    version = capture(compiler, "--version").splitlines()[0]
    tracked = (ROOT.parent/".git").exists() and shutil.which("git")
    commit = capture("git", "rev-parse", "HEAD") if tracked else "unversioned"
    dirty = bool(capture("git", "status", "--porcelain", "--", ".")) if tracked else None
    info = dict(started=datetime.now().astimezone().isoformat(), compiler=version,
                flags=flags, system=platform.platform(), cpu=platform.processor(),
                logical_cores=os.cpu_count(), command_args=dict(quick=args.quick, hpcg=args.hpcg),
                core_revision=commit, course_source_modified=dirty,
                upstream=REV if args.hpcg else None, upstream_src_tree=REFERENCE_TREE if args.hpcg else None,
                python=platform.python_version(), omp={k:v for k,v in os.environ.items()
                    if k in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY","OMP_THREAD_LIMIT")})
    (out/"environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    # Use relative paths for the C++ programs when the checkout path is non-ASCII.
    data_arg = data.relative_to(ROOT) if data.is_relative_to(ROOT) else data
    if not args.quick:
        run(sys.executable, "scripts/fetch_matrices.py", data_arg, "--verify-only", output=out/"inputs.txt")

    def build(name, source, extra=()):
        exe = BUILD/(name+(".exe" if os.name=="nt" else ""))
        run(compiler, *flags, source, *extra, "-o", exe.relative_to(ROOT))
        return exe

    test = build("kernel_test","tests/kernel_test.cpp")
    run(test, output=out/"kernel_tests.txt")
    print((out/"kernel_tests.txt").read_text(encoding="utf-8").strip(), flush=True)
    if not args.quick:
        run(build("matrix_test","tests/matrix_test.cpp"), data_arg, output=out/"matrix_tests.txt")
        print((out/"matrix_tests.txt").read_text(encoding="utf-8").strip(), flush=True)
    extra = []
    if args.hpcg:
        extra=["-DWITH_HPCG","-DHPCG_NO_MPI","-I../src","../src/ComputeSPMV_ref.cpp"]
    bench = build("bench","src/bench.cpp",extra)
    if not args.quick:
        cal = build("calibrate","src/calibrate.cpp")
        run(cal, output=out/"calibration.csv")
        time.sleep(1)
    run(bench, "--quick" if args.quick else data_arg, output=out/"raw.csv")
    run(sys.executable,"scripts/summarize.py",out)
    print("Results:", out)


if __name__ == "__main__":
    main()
