"""Check the measurement grid and summarize complete trials with no dependencies."""
import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles
import tempfile


RAW = ("matrix rows cols nnz threads method trial batch ms plan_us rho balanced simd "
       "shared_rows max_abs_error").split()
CAL = "threads trial bandwidth_GBs compute_GFLOPs".split()


def verify(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(file, schema):
    with file.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        verify(sorted(rows.fieldnames or []) == sorted(schema), f"{file.name}: unexpected columns")
        for row in rows:
            loc = f"{file.name}:{rows.line_num}"
            verify(None not in row and all(row.values()), f"{loc}: incomplete or extra fields")
            yield loc, row


def number(row, name, loc, *, integer=False, minimum=0):
    try:
        value = (int if integer else float)(row[name])
    except ValueError as exc:
        raise ValueError(f"{loc}: invalid {name}") from exc
    verify((integer or math.isfinite(value)) and value >= minimum, f"{loc}: invalid {name}")
    return value


def shapes(quick):
    n = 12000 if quick else 240000
    result = {f"{pattern}_{k}": (n, n, n*k) for k in (4, 12, 24)
              for pattern in ("uniform", "shuffled", "clustered")}
    side = 20 if quick else 64
    result["stencil27"] = (side**3, side**3, (3*side-2)**3)
    if not quick:
        result["mac_econ_fwd500"] = (206500, 206500, 1273389)
        result["email-EuAll"] = (265214, 265214, 420045)
    return result


def measurements(root, dimensions, threads, quick):
    groups = defaultdict(list)
    metadata, imbalance = {}, {}
    fixed = {"rows": "000", "nnz": "100", "avx2": "010", "nnz_avx2": "110", "hpcg": "000"}
    for loc, r in read(root/"raw.csv", RAW):
        name, method = r["matrix"], r["method"]
        nt = number(r, "threads", loc, integer=True, minimum=1)
        key = name, nt, method
        shape = tuple(number(r, f, loc, integer=True, minimum=1) for f in ("rows", "cols", "nnz"))
        verify(shape == dimensions.get(name) and nt in threads, f"{loc}: unexpected shape or team for {key}")
        verify(number(r, "batch", loc, integer=True) == (1 if quick else 3), f"{loc}: incorrect batch")
        number(r, "trial", loc, integer=True, minimum=1)
        verify(number(r, "ms", loc) > 0, f"{loc}: expected positive ms")
        rho = number(r, "rho", loc, minimum=1)
        verify(rho <= nt and imbalance.setdefault((name, nt), rho) == rho, f"{loc}: inconsistent rho")
        flags = [r[k] for k in ("balanced", "simd", "shared_rows")]
        verify(all(f in ("0", "1") for f in flags), f"{loc}: invalid plan flags")
        verify((method == "adaptive" and flags[1:] != ["0", "1"]) or
               "".join(flags) == fixed.get(method), f"{loc}: incompatible plan flags for {method}")
        # The benchmark records these once per configuration, outside the timing loop.
        current = (number(r, "plan_us", loc), number(r, "max_abs_error", loc), *flags)
        verify(metadata.setdefault(key, current) == current, f"{loc}: configuration changed for {key}")
        groups[key].append(r)
    return groups


def calibration(root, threads):
    groups = defaultdict(list)
    for loc, r in read(root/"calibration.csv", CAL):
        nt = number(r, "threads", loc, integer=True)
        trial = number(r, "trial", loc, integer=True)
        verify(nt in threads and 1 <= trial <= 7, f"{loc}: unexpected calibration key")
        b, c = (number(r, name, loc) for name in ("bandwidth_GBs", "compute_GFLOPs"))
        verify(b > 0 and c > 0, f"{loc}: expected positive calibration values")
        groups[nt].append((trial, b, c))
    peaks = []
    for nt in threads:
        group = groups[nt]
        verify(sorted(x[0] for x in group) == list(range(1, 8)), f"calibration trials for {nt} threads")
        b, c = (median(x[k] for x in group) for k in (1, 2))
        peaks.append(dict(threads=nt, triad_GBs=b, fma_GFLOPs=c, ridge_flop_per_byte=c/b))
    return peaks


def publish(root, outputs, check):
    # Finish all numerical checks before replacing any existing summary.
    tables = {}
    for name, records in outputs.items():
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=records[0].keys())
        writer.writeheader()
        for row in records:
            verify(all(math.isfinite(v) for v in row.values() if isinstance(v, float)),
                   f"{name}: nonfinite derived value")
            writer.writerow(row)
        tables[name] = buf.getvalue()
    if check:
        for name, expected in tables.items():
            actual = (root/name).read_text(encoding="utf-8")
            verify(actual.splitlines() == expected.splitlines(), f"{name}: stored summary differs")
        return
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name, content in tables.items():
            (Path(tmp)/name).write_bytes(content.encode("utf-8"))
        for name in tables:
            (Path(tmp)/name).replace(root/name)


def summarize(root, check=False):
    meta = json.loads((root/"environment.json").read_text(encoding="utf-8"))
    args = meta.get("command_args") if isinstance(meta, dict) else None
    verify(isinstance(args, dict) and all(type(args.get(k)) is bool for k in ("quick", "hpcg")),
           "environment.json: expected boolean quick and hpcg flags")
    quick = args["quick"]
    threads = [1, 6] if quick else [1, 2, 4, 6, 12]
    repeats = 3 if quick else 20
    matrices = shapes(quick)
    groups = measurements(root, matrices, threads, quick)
    methods=["rows","nnz","avx2","nnz_avx2","adaptive"]
    expected={(m,t,v) for m in matrices for t in threads for v in methods}
    if args["hpcg"]:
        expected.update(("stencil27",t,"hpcg") for t in threads)
    verify(set(groups)==expected,"missing or unexpected matrix/method/thread combination")
    stats={}
    for key, rows in groups.items():
        verify(sorted(int(r["trial"]) for r in rows)==list(range(1,repeats+1)), f"trial grid for {key}")
        vals=[float(r["ms"]) for r in rows]
        q1,mid,q3=quantiles(vals,n=4,method="inclusive")
        stats[key]=q1,mid,q3
    result=[]
    for key in sorted(groups):
        m,t,v=key
        r=groups[key][0]
        n,cols,nz=[int(r[k]) for k in ("rows","cols","nnz")]
        q1,ms,q3=stats[key]
        # A single logical pass over CSR, x and y. Not measured DRAM transactions.
        traffic=12*nz+4*(n+1)+8*cols+8*n
        base=stats[m,t,"rows"][1]
        result.append(dict(matrix=m,threads=t,method=v,rows=n,cols=cols,nnz=nz,
            density=nz/(n*cols),rho=float(r["rho"]),balanced=r["balanced"],simd=r["simd"],
            shared_rows=r["shared_rows"],median_ms=ms,q1_ms=q1,q3_ms=q3,
            plan_us=float(r["plan_us"]),vs_rows=base/ms,
            same_method_scaling=stats[m,1,v][1]/ms,GFLOPs=2*nz/ms/1e6,
            effective_GBs=traffic/ms/1e6,AI=2*nz/traffic,
            max_abs_error=max(float(row["max_abs_error"]) for row in groups[key])))
    outputs = {"summary.csv": result}
    if not quick:
        outputs["peaks.csv"] = calibration(root, threads)
    publish(root, outputs, check)
    print(f"PASS: {len(result)} configurations, {sum(map(len,groups.values()))} timings")
    for r in result:
        if r["threads"]==6 and r["method"]=="adaptive":
            print(f"{r['matrix']:<18} {r['median_ms']:.4f} ms, {r['vs_rows']:.3f}x vs rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--check", action="store_true", help="compare archived summaries without writing files")
    options = cli.parse_args()
    try:
        summarize(options.directory, options.check)
    except (ValueError, OSError, csv.Error, ArithmeticError) as exc:
        cli.error(str(exc))
