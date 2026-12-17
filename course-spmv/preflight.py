"""Offline checks for the HPCG course fork, GCC, CPU features and original inputs."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from run import ROOT, check_reference
from scripts.fetch_matrices import fetch

# Compile for the baseline architecture. An unsupported target must fail with
# a useful error before any native AVX2 or FMA instruction can be executed.
PROBE = r"""
#include <cstdio>
#include <initializer_list>
#include <omp.h>
#if !defined(__x86_64__)
#error This experiment needs an x86-64 GCC target
#endif
int main() {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        std::fputs("AVX2 and FMA are required on this CPU or VM.\n", stderr);
        return 2;
    }
    omp_set_dynamic(0);
    for (int expected : {1, 2, 4, 6, 12}) {
        int actual = 0;
        #pragma omp parallel num_threads(expected)
        {
            #pragma omp single
            actual = omp_get_num_threads();
        }
        if (actual != expected) {
            std::fprintf(stderr, "Requested %d threads, got %d. Check OMP_THREAD_LIMIT.\n",
                         expected, actual);
            return 3;
        }
    }
    std::puts("PASS  AVX2, FMA and OpenMP teams of 1, 2, 4, 6 and 12");
}
"""


def probe(compiler):
    if not shutil.which(compiler):
        raise RuntimeError("Set CXX to the g++ executable or put g++ on PATH.")
    if platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("Course kernels require an x86-64 host with AVX2 and FMA.")
    # A temporary executable and no persistent changes to the checkout.
    with tempfile.TemporaryDirectory(prefix="spmv-probe-") as tmp:
        exe = Path(tmp) / ("probe.exe" if os.name == "nt" else "probe")
        flags = ["-std=c++17", "-fopenmp"]
        if os.name == "nt":
            flags.append("-static")
        subprocess.run([compiler, *flags, "-x", "c++", "-", "-o", str(exe)],
                       input=PROBE, text=True, check=True)
        subprocess.run([str(exe)], check=True)


def check():
    if sys.version_info < (3, 9):
        raise RuntimeError("Use Python 3.9 or newer.")
    if not shutil.which("git"):
        raise RuntimeError("Install Git, then clone the course/spmv branch.")
    check_reference()
    fetch(ROOT / "inputs", verify_only=True)
    compiler = os.environ.get("CXX", "g++")
    probe(compiler)
    if (os.cpu_count() or 0) < 12:
        print("NOTE  Fewer than 12 logical CPUs. The largest team can oversubscribe.")
    print("PASS  Original HPCG src tree and both input digests")


if __name__ == "__main__":
    try:
        check()
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit("Preflight failed. " + str(exc))
