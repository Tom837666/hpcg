"""Check paired statistics and reject incomplete locality experiments."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from locality import analyze


def fixture():
    variants = [("rows", "local"), ("avx2", "local"),
                ("rows", "permuted"), ("avx2", "permuted")]
    rows = []
    # Per-seed ratios 2, 1/10 and 3. A ratio of pooled medians would be 3/2.
    for seed, local, permuted in ((11, 2, 4), (23, 30, 3), (47, 1, 3)):
        for t in range(16):
            for slot in range(4):
                method, layout = variants[(slot+t)%4]
                first = layout == "local"
                rows.append(dict(rows=4096, nnz=49152, threads=1, seed=seed, method=method,
                                 layout=layout, trial=t+1, slot=slot+1, batch=3,
                                 window_rows=256, windows=16, blocks=4096 if first else 6144,
                                 ms=local if first else permuted))
    return rows


class LocalityAnalysis(unittest.TestCase):
    def summarize(self, rows):
        return analyze(rows, [4096], [1], [11, 23, 47])

    def test_paired_statistics(self):
        results = self.summarize(fixture()[::-1])
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertEqual(result["local_blocks_per_window"], 256)
            self.assertEqual(result["permuted_blocks_per_window"], 384)
            self.assertEqual(result["footprint_ratio"], 1.5)
            self.assertEqual(result["median_permuted_vs_local"], 2)
            self.assertEqual(result["local_wins"], 2)

    def test_corruption(self):
        rows = fixture()
        for field, value in (("nnz", 10), ("threads", 3), ("seed", 17), ("layout", "invalid"),
                             ("method", "bogus"), ("window_rows", 128), ("blocks", 1),
                             ("windows", 17), ("blocks", 8193), ("blocks", 4157), ("batch", 0), ("trial", 0),
                             ("slot", 2), ("ms", "nan"), ("ms", 0), ("ms", "inf")):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                broken = deepcopy(rows)
                broken[0][field] = value
                self.summarize(broken)

    def test_incomplete_or_biased_order(self):
        rows = fixture()
        for broken in (rows[1:], rows[:-64], rows + [rows[1]]):
            with self.assertRaises(ValueError):
                self.summarize(broken)
        # Keep every time slot filled but give two variants unequal slot counts.
        rows[0]["slot"], rows[1]["slot"] = rows[1]["slot"], rows[0]["slot"]
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            self.summarize(rows)


if __name__ == "__main__":
    unittest.main()
