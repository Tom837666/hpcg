"""Check the measurement grid and summarize complete trials with no dependencies."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles
import sys


def read(file):
    with file.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def save(file, records):
    with file.open("w", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def verify(condition, msg):
    if not condition:
        raise ValueError(msg)


def summarize(root):
    meta=json.loads((root/"environment.json").read_text(encoding="utf-8"))
    quick=meta["command_args"]["quick"]
    threads=[1,6] if quick else [1,2,4,6,12]
    repeats=3 if quick else 20
    matrices=[f"{pattern}_{k}" for k in (4,12,24) for pattern in ("uniform","shuffled","clustered")]
    matrices.append("stencil27")
    if not quick:
        matrices.extend(["mac_econ_fwd500","email-EuAll"])
    groups=defaultdict(list)
    for r in read(root/"raw.csv"):
        key=r["matrix"],int(r["threads"]),r["method"]
        groups[key].append(r)
    methods=["rows","nnz","avx2","nnz_avx2","adaptive"]
    expected={(m,t,v) for m in matrices for t in threads for v in methods}
    if meta["command_args"]["hpcg"]:
        expected.update(("stencil27",t,"hpcg") for t in threads)
    verify(set(groups)==expected,"missing or unexpected matrix/method/thread combination")
    stats={}
    for key, rows in groups.items():
        verify(sorted(int(r["trial"]) for r in rows)==list(range(1,repeats+1)),str(key))
        vals=[float(r["ms"]) for r in rows]
        verify(all(math.isfinite(v) and v>0 for v in vals),str(key))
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
    save(root/"summary.csv",result)
    if not quick:
        cal=list(read(root/"calibration.csv"))
        verify(len(cal)==35,"calibration grid")
        peaks=[]
        for t in threads:
            group=[r for r in cal if int(r["threads"])==t]
            verify(sorted(int(r["trial"]) for r in group)==list(range(1,8)),"missing trial")
            b,c=[median(float(r[k]) for r in group) for k in ("bandwidth_GBs","compute_GFLOPs")]
            verify(0<b<math.inf and 0<c<math.inf,"invalid calibration")
            peaks.append(dict(threads=t,triad_GBs=b,fma_GFLOPs=c,ridge_flop_per_byte=c/b))
        save(root/"peaks.csv",peaks)
    print(f"PASS: {len(result)} configurations, {sum(map(len,groups.values()))} timings")
    for r in result:
        if r["threads"]==6 and r["method"]=="adaptive":
            print(f"{r['matrix']:<18} {r['median_ms']:.4f} ms, {r['vs_rows']:.3f}x vs rows")


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
