"""Exercise data shape, order, numeric guards, and paired statistics without a compiler."""
import argparse
import csv
import io
from statistics import median
from unittest import TestCase, main
from unittest.mock import patch

import analyze
import study


def fixture():
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(analyze.FIELDS)
    for case, shape, calls, trial, pos, method in analyze.scheduled("quick"):
        hits = {-1: 56, 0: 0, 40: 26, 100: 66}[case[1]]
        scan = analyze.scans(method, hits, calls)
        # Different orders make the ratio of the medians different from
        # the median of the ten paired ratios.
        elapsed = (11 - trial if method == "candidate" else trial) * calls
        writer.writerow([*case, *shape[:2], calls, trial, pos, method, hits, shape[2],
                         int(scan), shape[2] if scan else 0, 0.0, elapsed])
    return buf.getvalue()


class StudyTest(TestCase):
    def setUp(self):
        self.text = fixture()

    def parse(self, text):
        return analyze.parse(io.StringIO(text), "quick")

    def test_every_case_and_position(self):
        from collections import Counter
        self.assertEqual(len(list(analyze.cases("full"))), 43)
        rows = list(analyze.scheduled("full"))
        self.assertEqual(len(rows), 6450)
        positions = Counter((c, n, s, m) for c, _, n, _, s, m in rows)
        self.assertEqual(set(positions.values()), {2})
        self.assertEqual(len(positions), 43 * 3 * 5 * 5)

    def test_paired_statistics(self):
        summary = list(analyze.summarize(*self.parse(self.text)))
        self.assertEqual(len(summary), 12)
        for row in summary:
            self.assertEqual(row["candidate_wins"], 5)
            self.assertEqual(float(row["current_over_repeat"]), 1.0)
            self.assertAlmostEqual(float(row["current_over_candidate"]),
                                   median(t / (11 - t) for t in range(1, 11)))
            self.assertEqual(row["candidate_ms"], row["current_ms"])

    def test_scan_decisions(self):
        self.assertFalse(analyze.scans("candidate", 67, 1))
        for method, n, gate in (("current", 50, 34), ("repeat", 1, 34),
                                ("candidate", 10, 23), ("candidate", 50, 14)):
            self.assertFalse(analyze.scans(method, gate - 1, n))
            self.assertTrue(analyze.scans(method, gate, n))

    def test_corrupt_observation(self):
        rows = self.text.splitlines(True)
        for field, bad in [("hits", "1"), ("slot", "3"), ("nnz", "11"), ("scanned", "1"),
                           ("total_ms", "nan"), ("total_ms", "0"), ("total_ms", "inf"),
                           ("max_scaled_error", "-1"), ("max_scaled_error", "1e-9"),
                           ("max_scaled_error", "nan"), ("available", "12"),
                           ("shared_rows", "1"), ("method", "candidate")]:
            with self.subTest(field=field, value=bad):
                first = rows[1].strip().split(",")
                first[analyze.FIELDS.index(field)] = bad
                with self.assertRaises(ValueError):
                    self.parse(rows[0] + ",".join(first) + "\n" + "".join(rows[2:]))

    def test_missing_duplicate_or_bad_schema(self):
        a = self.text.splitlines(True)
        for bad in (a[:-1], a + a[1:2], a[:2] + a[1:2] + a[3:], a[1:]):
            with self.assertRaises(ValueError):
                self.parse("".join(bad))

    def test_cpu_list(self):
        self.assertEqual(study.placement("auto"), "auto")
        self.assertEqual(study.placement("0,2,4,6,8,10"), "0,2,4,6,8,10")
        for value in ("", "0,1", "0,1,1,2,3,4", "1,2,-3,4,5,6", "1,2,3,4,5,6,7"):
            with self.assertRaises(argparse.ArgumentTypeError):
                study.placement(value)

    def test_no_overwrite_or_compile_on_conflict(self):
        with patch("study.preflight.check") as check:
            with self.assertRaises(FileExistsError):
                study.run("quick", "auto", study.HERE)
            check.assert_not_called()

    def test_missing_compiler(self):
        with patch("study.preflight.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "CXX"):
                study.preflight.probe("not-a-compiler")


if __name__ == "__main__":
    main()
