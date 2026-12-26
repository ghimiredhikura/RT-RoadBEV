"""Report paired frame differences and recording-clustered uncertainty."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from roadbev.dataset import RSRD
from roadbev.holdout import DenseHoldout

def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {r["frame"]: float(r["mae_cm"]) for r in rows}

def main(a):
    baseline = read(a.results/(a.baseline+".csv"))
    student = read(a.results/(a.model+".csv"))
    ds = DenseHoldout(a.data) if a.split=="dense" else RSRD(False,True,2,a.data)
    rows=list(ds.rows.values()) if a.split=="dense" else ds.data_all
    assert set(baseline) == set(student) == {r["time"] for r in rows}
    stats = {}
    for row in rows:
        # The dense-test release combines drives in one directory. Cluster
        # these timestamps by acquisition day, retaining within-day dependence.
        key = row["time"][:8] if a.split=="dense" else row["path"].split("/")[-1]
        # Continuous excerpts tagged '-conti' share the parent drive.
        if key.endswith("-conti"):
            key = key[:19]
        f = row["time"]
        stats.setdefault(key,[]).append(student[f]-baseline[f])
    totals = np.array([[sum(xs),len(xs)] for xs in stats.values()])
    rng = np.random.default_rng(42)
    boot = totals[rng.integers(len(totals),size=(10000,len(totals)))].sum(1)
    by_drive = {key:dict(frames=len(xs),delta_cm=float(np.mean(xs))) for key,xs in stats.items()}
    out=dict(baseline=a.baseline,frames=len(student),improved_frames=sum(student[k]<baseline[k] for k in student),
             cluster_unit="acquisition day" if a.split=="dense" else "recording folder",
             delta_cm=totals[:,0].sum()/totals[:,1].sum(),
             cluster_bootstrap_95_cm=np.percentile(boot[:,0]/boot[:,1],[2.5,97.5]).tolist(),
             improved_drives=sum(x["delta_cm"]<0 for x in by_drive.values()),
             drives=by_drive)
    (a.results/(a.model+"-differences.json")).write_text(json.dumps(out,indent=2))
    print("Mean delta and drive-bootstrap interval",out["delta_cm"],out["cluster_bootstrap_95_cm"])

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--model",default="aggressive-fused")
    parser.add_argument("--baseline",default="teacher-fused")
    parser.add_argument("--split",choices=["paper","dense"],default="paper")
    main(parser.parse_args())
