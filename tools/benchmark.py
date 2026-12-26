"""Paired batch-one inference and accuracy on the published 371-frame split."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from roadbev.dataset import RSRD
from tools.evaluate import scores
from roadbev.network import build_student, load_student, optimize_layout
from roadbev.holdout import DenseHoldout
from roadbev.runtime import Deployment
from roadbev.subpixel import addresses

def stereo_input(sample):
    images = torch.stack(sample[:2])[None].cuda()
    uv = torch.stack(sample[4:6])
    offsets = (uv[:,1]*480 + uv[:,0]).int()[None].cuda()
    return images, offsets

@torch.inference_mode()
def main(args):
    ds = DenseHoldout(args.data) if args.split == "dense" else RSRD(False,True,2,args.data)
    assert len(ds) == (296 if args.split == "dense" else 371)
    variants = {"student-amp":load_student(args.checkpoint).eval()}
    if args.teacher:
        teacher = build_student(288,1,torch.load(args.teacher,map_location="cpu",weights_only=True))
        variants["teacher-amp"] = optimize_layout(teacher).eval()
    if args.previous:
        variants["previous-amp"] = load_student(args.previous).eval()
    if args.aggressive:
        variants["aggressive-amp"] = load_student(args.aggressive).eval()
    if args.fused or args.fused_only:
        variants.update({key.replace("-amp","-fused"):Deployment(net).eval() for key,net in list(variants.items())})
    if args.fused_only:
        variants = {key:net for key,net in variants.items() if key.endswith("-fused")}
    save_key = "student-fused" if args.fused or args.fused_only else "student-amp"
    precise = {k:getattr(getattr(n,"model",n),"subpixel",0) for k,n in variants.items()}
    def prepare(sample,i):
        base=stereo_input(sample)
        if base[1].min().item()<0 or base[1].max().item()>=264*480:
            raise ValueError(f"Projection outside the feature plane at {sample[-1]}")
        if any(precise.values()):
            fine=(base[0],addresses(ds,ds.data_all[i])[None].cuda())
        else:
            fine=base
        return {k:fine if flag else base for k,flag in precise.items()}
    rng = np.random.default_rng(42)
    args.out.mkdir(parents=True,exist_ok=True)
    rows = {k:[] for k in variants}
    with torch.autocast("cuda", dtype=torch.float16):
        inputs = prepare(ds[0],0)
        for _ in range(15):
            for key,net in variants.items():
                net(*inputs[key])
        for i in range(len(ds)):
            sample = ds[i]
            inputs = prepare(sample,i)
            for key in rng.permutation(list(variants)):
                torch.cuda.synchronize()
                start = time.perf_counter()
                height, _ = variants[key](*inputs[key])
                torch.cuda.synchronize()
                ms = 1000*(time.perf_counter()-start)
                height = height[0].cpu()
                if key == save_key:
                    np.save(args.out/(sample[-1]+".npy"), height.numpy())
                rows[key].append([sample[-1],*scores(height,sample[2],sample[3]),ms])
            if (i+1)%100 == 0:
                print("Evaluated", i+1, flush=True)
    summary = {}
    for key, measurements in rows.items():
        with (args.out/(key+".csv")).open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame","mae_cm","rmse_cm","bad_0_5_pct","gpu_forward_ms"])
            writer.writerows(measurements)
        values = np.array([r[1:] for r in measurements])
        mae,rmse,bad,ms = values.mean(0)
        summary[key] = dict(frames=len(ds),mae_cm=mae,rmse_cm=rmse,bad_0_5_pct=bad,ms=ms,
                            median_ms=np.median(values[:,3]),p95_ms=np.percentile(values[:,3],95),
                            fps=1000/ms,params=sum(p.numel() for p in variants[key].parameters()))
    summary["environment"] = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                                  cuda=torch.version.cuda, checkpoint=str(args.checkpoint), split=args.split,
                                  timing="synchronized batch-one GPU forward, paired order randomized, excludes CPU preprocessing and transfers")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--teacher",type=Path,help="Optional full RT-RoadBEV state dictionary for comparison")
    parser.add_argument("--previous",type=Path,help="Optional larger pruned checkpoint for paired evaluation")
    parser.add_argument("--aggressive",type=Path,help="Optional smaller pruned checkpoint for paired evaluation")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--split",choices=["paper","dense"],default="paper")
    parser.add_argument("--fused",action="store_true")
    parser.add_argument("--fused-only",action="store_true")
    torch.set_num_threads(2)
    main(parser.parse_args())
