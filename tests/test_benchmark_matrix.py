"""Offline end-to-end checks for the custom Matrix Market driver."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments"))
import benchmark_matrix as tool


def read(path):
    with path.open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


class LocalMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/"build").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT/"build")
        cls.addClassCleanup(tmp.cleanup)
        cls.exe, cls.meta = tool.compile_kernel(Path(tmp.name))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.matrix = self.dir/"个人 矩阵.mtx"
        self.vector = self.dir/"输入 向量.txt"
        self.out = self.dir/"测量 结果"

    def run_case(self, source, vector=None, teams=(1,)):
        self.matrix.write_bytes(source.encode("ascii"))
        if vector is not None:
            self.vector.write_bytes(vector.encode("ascii"))
        return tool.benchmark(self.exe, self.meta, self.matrix,
                              self.vector if vector is not None else None, list(teams), self.out)

    def product(self):
        return [float(row["y"]) for row in read(self.out/"product.csv")]

    def test_hand_example(self):
        teams = (1, 2) if min(os.cpu_count() or 1, int(os.environ.get("OMP_THREAD_LIMIT", 2))) > 1 else (1,)
        source = (ROOT/"examples/three.mtx").read_text(encoding="ascii")
        vector = (ROOT/"examples/three-x.txt").read_text(encoding="ascii")
        summary = self.run_case(source, vector, teams)
        self.assertEqual(self.product(), [2., 10., 8.])
        self.assertEqual(len(read(self.out/"raw.csv")), len(teams)*6*12)
        self.assertEqual(len(summary), len(teams)*6)
        self.assertEqual({r["method"] for r in summary}, set(tool.METHODS))
        self.assertTrue(all(r["nnz"] == 5 and r["max_abs_error"] == 0 for r in summary))
        meta = json.loads((self.out/"environment.json").read_bytes())
        self.assertEqual(meta["matrix_sha256"], hashlib.sha256(source.encode("ascii")).hexdigest())
        self.assertEqual(meta["vector_sha256"], hashlib.sha256(vector.encode("ascii")).hexdigest())
        self.assertEqual((meta["product_method"], meta["product_threads"]), ("adaptive", 1))

    def test_unsorted_rectangular_with_duplicate_and_empty_row(self):
        source = ("%%MatrixMarket matrix coordinate integer general\n4 5 5\n"
                  "3 3 5\n1 5 4\n4 1 -2\n3 3 -1\n1 4 2\n")
        self.run_case(source, "1 2 3\n4 5\n")
        self.assertEqual(self.product(), [28., 0., 12., -2.])

    def test_generated_vector(self):
        self.run_case("%%MatrixMarket matrix coordinate pattern general\n2 3 2\n1 3\n2 1\n")
        self.assertEqual(self.product(), [(2*37+17-515)/517, (17-515)/517])
        meta = json.loads((self.out/"environment.json").read_bytes())
        self.assertIsNone(meta["vector_sha256"])

    def test_zero_matrix(self):
        self.run_case("%%MatrixMarket matrix coordinate real general\n7 3 0\n")
        self.assertEqual(self.product(), [0.]*7)

    def test_invalid_data_never_publishes(self):
        for vector in ("1 2", "1 2 3 4", "1 inf 3", "1 2 nan", "1+2 3", "1 2 3junk"):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                self.run_case("%%MatrixMarket matrix coordinate pattern general\n2 3 0\n", vector)
            self.assertFalse(self.out.exists())
        for payload in ("1 1 2\n1 1 0", "0 1 0", "1 1 1\n1 1 1e308"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.run_case("%%MatrixMarket matrix coordinate real general\n"+payload, "1e308")
            self.assertFalse(self.out.exists())

    def test_rejects_corrupt_trial_data(self):
        self.run_case("%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 7\n", "3")
        text = (self.out/"raw.csv").read_text(encoding="ascii")
        lines = text.splitlines()
        for bad in ("\n".join(lines[:-1]), text+lines[1]+"\n", text.replace(",3,", ",0,", 1)):
            with self.assertRaises(ValueError):
                tool.summarize(bad, [1])

    def test_cli_checks_paths_before_compiling(self):
        self.out.mkdir()
        keep = self.out/"summary.csv"
        keep.write_bytes(b"keep")
        entry = ROOT/"experiments/benchmark_matrix.py"
        for args in (["missing.mtx"], [str(ROOT/"examples/three.mtx"), "--threads", "1", "1"],
                     [str(ROOT/"examples/three.mtx"), "--out", str(self.out)]):
            proc = subprocess.run([sys.executable, entry, *args], cwd=self.dir, capture_output=True,
                                  env={**os.environ, "CXX": "unavailable-compiler"})
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn(b"unavailable-compiler", proc.stderr)
        self.assertEqual(keep.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
