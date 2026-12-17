"""Validate every block of the paired experiment and summarize each seed separately."""
from collections import defaultdict
import csv
import io
import math
from pathlib import Path
from statistics import median, quantiles

FIELDS = ("matrix,percent,seed,rows,nnz,calls,trial,slot,method,hits,available,"
          "scanned,shared_rows,max_scaled_error,total_ms").split(",")
METHODS = ("rows", "current", "repeat", "scan", "candidate")
COUNTS = (1, 10, 50)
SEEDS = (313, 419, 547, 617, 733)
SHARES = (0, 10, 20, 30, 40, 50, 70, 100)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cases(mode):
    """Expected input sequence, dimensions and exact reusable row counts."""
    if mode == "quick":
        for p in (0, 40, 100):
            yield ("controlled", p, 101), (7680, 92160, 7680 * p // 100)
        yield ("stencil20", -1, 0), (8000, 195112, 6396)
        return
    require(mode == "full", "unknown run type")
    for i, seed in enumerate(SEEDS):
        for j in range(len(SHARES)):
            p = SHARES[(i * 3 + j) % len(SHARES)]
            yield ("controlled", p, seed), (192000, 2304000, 192000 * p // 100)
        if i == 0:
            yield ("stencil27", -1, 0), (262144, 6859000, 245756)
        if i == 2:
            yield ("email-EuAll", -1, 0), (265214, 420045, 0)
        if i == 4:
            yield ("mac_econ_fwd500", -1, 0), (206500, 1273389, 0)


def scheduled(mode):
    for offset, (instance, dimensions) in enumerate(cases(mode)):
        for ci in range(3):
            calls = COUNTS[(ci + offset) % len(COUNTS)]
            for trial in range(10):
                for slot in range(5):
                    pos = 4 - slot if trial % 2 else slot
                    method = METHODS[(offset + ci + trial // 2 + pos) % len(METHODS)]
                    yield instance, dimensions, calls, trial + 1, slot + 1, method


def scans(method, hits, calls):
    if method == "scan":
        return True
    if method in ("current", "repeat"):
        return hits >= 34
    if method == "candidate":
        return hits >= {1: 68, 10: 23, 50: 14}[calls]
    return False


def parse(stream, mode):
    src = csv.DictReader(stream)
    require(src.fieldnames == FIELDS, "unrecognized raw CSV header")
    samples, hit_counts = defaultdict(dict), {}
    for i, spec in enumerate(scheduled(mode), 2):
        row = next(src, None)
        msg = f"raw.csv row {i}"
        require(row is not None and None not in row and None not in row.values(), msg + " missing or malformed")
        case, shape, calls, trial, slot, method = spec
        actual = row["matrix"], int(row["percent"]), int(row["seed"])
        require(actual == case, msg + " wrong case")
        require(tuple(int(row[k]) for k in ("rows", "nnz", "available")) == shape, msg + " shape")
        require(tuple(int(row[k]) for k in ("calls", "trial", "slot")) == (calls, trial, slot)
                and row["method"] == method, msg + " unbalanced or duplicated observation")
        hits = int(row["hits"])
        require(0 <= hits <= 67 and hit_counts.setdefault(case, hits) == hits, msg + " hit count")
        if shape[2] == 0:
            require(hits == 0, msg + " zero-coverage control")
        if case[0] in ("stencil20", "stencil27"):
            require(hits == (56 if mode == "quick" else 62), msg + " stencil samples")
        inspect = scans(method, hits, calls)
        require(int(row["scanned"]) == int(inspect) and
                int(row["shared_rows"]) == (shape[2] if inspect else 0), msg + " plan")
        ms, err = float(row["total_ms"]), float(row["max_scaled_error"])
        require(0 < ms < math.inf and 0 <= err <= 1e-10, msg + " time or error")
        samples[case, calls][trial, method] = ms
    require(next(src, None) is None, "extra observations")
    return samples, hit_counts


def summarize(samples, hits):
    """Medians of matched ratios, not ratios of independently pooled medians."""
    for (case, calls), block in sorted(samples.items()):
        rec = dict(matrix=case[0], percent=case[1], seed=case[2], calls=calls, hits=hits[case],
                   current_scan=int(scans("current", hits[case], calls)),
                   candidate_scan=int(scans("candidate", hits[case], calls)))
        trials = range(1, 11)
        for method in METHODS:
            rec[method + "_ms"] = median(block[t, method] for t in trials)
        for a, b in (("current", "candidate"), ("current", "repeat"), ("current", "scan"),
                     ("rows", "candidate"), ("rows", "current")):
            paired = [block[t, a] / block[t, b] for t in trials]
            rec[a + "_over_" + b] = median(paired)
            if b == "candidate" and a == "current":
                q1, _, q3 = quantiles(paired, n=4, method="inclusive")
                rec.update(q1=q1, q3=q3, candidate_wins=sum(x > 1 for x in paired))
        yield {k: format(v, ".12g") if isinstance(v, float) else v for k, v in rec.items()}


def render(folder: Path, mode: str) -> str:
    with (folder / "raw.csv").open(encoding="utf-8", newline="") as stream:
        samples, hits = parse(stream, mode)
    rows = list(summarize(samples, hits))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()
