"""Exercise the raw-data validator entirely offline with small, generated CSVs."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


def fixture(root, quick=True, hpcg=False):
    meta = {"command_args": {"quick": quick, "hpcg": hpcg}}
    (root/"environment.json").write_text(json.dumps(meta), encoding="utf-8")
    size = 12000 if quick else 240000
    shapes = [(f"{s}_{k}", size, k*size) for k in (4, 12, 24)
              for s in ("uniform", "shuffled", "clustered")]
    shapes.append(("stencil27", 8000, 195112) if quick else ("stencil27", 262144, 6859000))
    if not quick:
        shapes += [("email-EuAll", 265214, 420045), ("mac_econ_fwd500", 206500, 1273389)]
    raw = ["matrix rows cols nnz threads method trial batch ms plan_us rho balanced "
           "simd shared_rows max_abs_error".split()]
    flags = {"rows": "000", "nnz": "100", "avx2": "010", "nnz_avx2": "110", "adaptive": "000"}
    cal = ["threads trial bandwidth_GBs compute_GFLOPs".split()]
    for nt in ([1, 6] if quick else [1, 2, 4, 6, 12]):
        for i in range(1, 8):
            cal.append([nt, i, i, i*2])
        for name, n, nnz in shapes:
            methods = dict(flags)
            if hpcg and name == "stencil27":
                methods["hpcg"] = "000"
            for method, bits in methods.items():
                for trial in range(1, 4 if quick else 21):
                    raw.append([name, n, n, nnz, nt, method, trial, 1 if quick else 3,
                                trial*(2 if method == "rows" else 1), 0, 1, *bits, 0])
    write(root/"raw.csv", raw)
    if not quick:
        write(root/"calibration.csv", cal)
    return raw, cal


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.summary = self.root/"summary.csv"
        self.peaks = self.root/"peaks.csv"

    def summarize(self, check=False):
        with contextlib.redirect_stdout(io.StringIO()):
            summarize.summarize(self.root, check=check)

    def test_four_grids_and_read_only_verification(self):
        for quick, hpcg, count in ((True, False, 100), (True, True, 102),
                                   (False, False, 300), (False, True, 305)):
            with self.subTest(quick=quick, hpcg=hpcg):
                fixture(self.root, quick, hpcg)
                self.summarize()
                before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.iterdir()}
                self.summarize(check=True)
                self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns)
                                          for p in self.root.iterdir()})
                with self.summary.open(encoding="utf-8", newline="") as f:
                    stats = list(csv.DictReader(f))
                self.assertEqual(len(stats), count)
                item = next(r for r in stats if r["method"] == "adaptive")
                self.assertEqual(float(item["vs_rows"]), 2.)
                self.assertEqual(float(item["median_ms"]), 2. if quick else 10.5)
                self.assertEqual(self.peaks.exists(), not quick)
                if not quick:
                    with self.peaks.open(encoding="utf-8", newline="") as f:
                        peaks = list(csv.DictReader(f))
                    self.assertEqual(len(peaks), 5)
                    self.assertEqual(float(peaks[0]["ridge_flop_per_byte"]), 2.)

    def test_corrupt_individual_sample(self):
        raw, _ = fixture(self.root)
        self.summary.write_bytes(b"previous")
        for field, value in (("rows", 1), ("cols", 1), ("nnz", 1), ("threads", 5), ("trial", 1),
                             ("method", "unknown"), ("batch", 3), ("ms", 0), ("ms", "nan"),
                             ("plan_us", -1), ("plan_us", 4), ("rho", "inf"), ("rho", 2),
                             ("simd", 1), ("shared_rows", 2), ("balanced", -1),
                             ("max_abs_error", "nan"), ("max_abs_error", 2)):
            with self.subTest(field=field, value=value):
                bad = raw[2].copy()
                bad[raw[0].index(field)] = value
                write(self.root/"raw.csv", [*raw[:2], bad, *raw[3:]])
                with self.assertRaises(ValueError):
                    self.summarize()
                self.assertEqual(self.summary.read_bytes(), b"previous")

    def test_invalid_schema_and_environment(self):
        raw, _ = fixture(self.root)
        for bad in (raw[:-1], raw + [raw[-1]], [raw[0]+["ms"], *raw[1:]],
                    [raw[0], raw[1][:-1], *raw[2:]], [raw[0], raw[1]+[99], *raw[2:]]):
            write(self.root/"raw.csv", bad)
            with self.assertRaises(ValueError):
                self.summarize()
        write(self.root/"raw.csv", raw)
        (self.root/"environment.json").write_text('{"command_args":{"quick":"false","hpcg":false}}')
        with self.assertRaisesRegex(ValueError, "environment"):
            self.summarize()
        self.assertFalse(self.summary.exists())

    def test_bad_calibration_preserves_both_summaries(self):
        _, cal = fixture(self.root, quick=False)
        self.summary.write_bytes(b"prior results")
        self.peaks.write_bytes(b"prior calibration")
        for first in ([1, 1, "nan", 2], [1, 1, 4, "inf"], [1, 1, 0, 5], [1, 2, 3, 4], [3, 1, 3, 4]):
            write(self.root/"calibration.csv", [cal[0], first, *cal[2:]])
            with self.assertRaises(ValueError):
                self.summarize()
            self.assertEqual(self.summary.read_bytes(), b"prior results")
            self.assertEqual(self.peaks.read_bytes(), b"prior calibration")

    def test_check_does_not_repair_stale_files(self):
        fixture(self.root, quick=False, hpcg=True)
        self.summarize()
        for path in (self.peaks, self.summary):
            good = path.read_bytes()
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, path.name):
                self.summarize(check=True)
            self.assertEqual(path.read_bytes(), b"tampered")
            path.write_bytes(good)


if __name__ == "__main__":
    unittest.main()
