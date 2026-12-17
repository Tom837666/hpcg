"""End-to-end tests for the offline plan inspector. No external matrices required."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PlanInspection(unittest.TestCase):
    def run_tool(self, folder, *args):
        return subprocess.run([sys.executable, ROOT / "explain.py", *args], cwd=folder,
                              capture_output=True, encoding="utf8", errors="replace")

    def test_generated_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "example plans" / "plans.csv"
            run = self.run_tool(tmp, "--out", output.relative_to(tmp))
            self.assertEqual(run.returncode, 0, run.stderr)
            with output.open(encoding="ascii", newline="") as src:
                rows = list(csv.DictReader(src))
        self.assertEqual(len(rows), 50)
        by_case = {(r["matrix"], int(r["threads"])): r for r in rows}
        self.assertEqual(len(by_case), 50)
        for (name, threads), r in by_case.items():
            with self.subTest(matrix=name, threads=threads):
                nnz = int(r["nnz"])
                for col, ratio in (("equal_row_nnz", "initial_rho"), ("adaptive_nnz", "adaptive_rho")):
                    loads = [int(x) for x in r[col].split("|")]
                    self.assertEqual(len(loads), threads)
                    self.assertEqual(sum(loads), nnz)
                    self.assertAlmostEqual(max(loads) * threads / nnz, float(r[ratio]), places=9)
                groups = ("panel16_rows", "panel4_rows", "gather_rows", "scalar_only_rows")
                self.assertEqual(sum(int(r[k]) for k in groups), int(r["rows"]))
        clustered = by_case["clustered_4", 6]
        self.assertEqual(float(clustered["initial_rho"]), 3.25)
        self.assertLess(float(clustered["adaptive_rho"]), 1.001)
        self.assertEqual(int(by_case["uniform_4", 6]["scalar_only_rows"]), 240000)
        self.assertEqual(int(by_case["uniform_24", 6]["gather_rows"]), 240000)
        grid = by_case["stencil27", 6]
        self.assertEqual(int(grid["panel16_rows"]) + int(grid["panel4_rows"]), 245756)
        self.assertEqual(int(grid["scalar_only_rows"]), 16388)

    def test_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "keep.csv"
            target.write_bytes(b"keep this measurement\n")
            run = self.run_tool(tmp, "--out", target)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Refusing to overwrite", run.stderr)
            self.assertEqual(target.read_bytes(), b"keep this measurement\n")

    def test_rejects_bad_inputs_without_downloading(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "mac_econ_fwd500.mtx"
            bad.write_bytes(b"invalid")
            output = Path(tmp) / "missing.csv"
            run = self.run_tool(tmp, "--data", tmp, "--out", output)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("SHA-256", run.stderr)
            self.assertEqual(bad.read_bytes(), b"invalid")
            self.assertFalse(output.exists())
            self.assertFalse((Path(tmp) / "email-EuAll.mtx").exists())


if __name__ == "__main__":
    unittest.main()
