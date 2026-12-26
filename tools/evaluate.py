"""RSRD-dense evaluation using the original per-image metrics."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from roadbev.dataset import RSRD
from roadbev.models.model import Elevation

def load_network(ds, file):
    net = Elevation(True, [ds.num_grids_x, ds.num_grids_y, ds.num_grids_z], ds.y_range, 0.5)
    state = torch.load(file, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.cuda().eval()

def scores(pred, gt, mask):
    valid = mask.bool() & (gt.abs() < 20)
    err = (pred[valid] - gt[valid]).abs()
    if not err.numel() or not torch.isfinite(err).all():
        raise ValueError("Invalid elevation map")
    return [err.mean().item(), err.square().mean().sqrt().item(), (err > 0.5).float().mean().item()*100]

def inputs(sample):
    return tuple(sample[i].unsqueeze(0).cuda() for i in (0,4,1,5))

@torch.inference_mode()
def evaluate(net, ds, indices, out):
    out.mkdir(parents=True, exist_ok=True)
    first = inputs(ds[indices[0]])
    for _ in range(10):
        net(*first)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for i in indices:
        sample = ds[i]
        args = inputs(sample)
        torch.cuda.synchronize()
        start = time.perf_counter()
        pred, times = net(*args)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start)*1000
        pred = pred[0].cpu()
        rows.append([sample[-1], *scores(pred, sample[2], sample[3]), elapsed,
                     times["feature_extraction_time"], times["ele_head_time"]])
        np.save(out / (sample[-1]+".npy"), pred.numpy())
    with (out/"metrics.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame","mae_cm","rmse_cm","bad_0.5_pct","ms","backbone_ms","head_ms"])
        writer.writerows(rows)
    values = np.array([item[1:] for item in rows])
    mae, rmse, bad, ms, backbone, head = values.mean(0)
    stats = dict(pairs=len(rows), mae_cm=mae, rmse_cm=rmse, bad_0_5_pct=bad,
                 ms=ms, fps=1000/ms, median_ms=np.median(values[:,3]), p95_ms=np.percentile(values[:,3],95),
                 backbone_ms=backbone, head_ms=head, params=sum(p.numel() for p in net.parameters()),
                 gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    (out/"summary.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2),flush=True)

if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--weights",type=Path,default=Path("teacher.pt"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    ds = RSRD(False,True,2,args.data)
    assert len(ds)==371
    evaluate(load_network(ds,args.weights),ds,range(args.limit or len(ds)),args.out)
