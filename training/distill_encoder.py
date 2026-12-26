"""Recover the compact stereo encoder against dense teacher features on random crops."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from roadbev.network import build_student, load_student, optimize_layout
from training.training_data import Samples
from training.train import validate

def main(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    ds = Samples()
    full = optimize_layout(build_student(288,1)).eval().requires_grad_(False)
    model = load_student(a.start).eval()
    model.ele_head.load_state_dict(full.ele_head.state_dict())
    model.ele_head.requires_grad_(False)
    encoder = model.feature_extraction
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=a.lr, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    best = math.inf
    a.out.mkdir(parents=True, exist_ok=False)
    for step in range(a.steps+1):
        if step % 250 == 0 or step == a.steps:
            values = validate(model, ds)
            with (a.out/"validation.csv").open("a",newline="") as f:
                w=csv.writer(f)
                if step==0: w.writerow(["step","mae_cm","rmse_cm","bad_0_5_pct"])
                w.writerow([step,*values])
            print("Encoder validation",step,values,flush=True)
            if values[0]<best:
                best=values[0]
                torch.save(dict(state=model.state_dict(),width=model.width,ratio=model.ratio,step=step),a.out/"best.pt")
        if step==a.steps: break
        patches=[]
        for i in rng.choice(ds.train,4,replace=False):
            # Draw both cameras from one rectangle so feature products remain comparable.
            top = rng.integers(0,528-256+1)
            left = rng.integers(0,960-384+1)
            pair = ds.data["images"][i,:,:,top:top+256,left:left+384]
            if rng.random()<0.5: pair=pair[...,::-1]
            patches.append(pair)
        imgs=torch.from_numpy(np.concatenate(patches)).cuda().float().div_(127.5).sub_(1)
        gains=torch.as_tensor(rng.uniform(0.85,1.15,(4,1,1,1)),device="cuda",dtype=torch.float32).repeat_interleave(2,0)
        imgs=(imgs*gains).clamp(-1,1).contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            with torch.no_grad(): target=full.feature_extraction(imgs)
            features=encoder(imgs)
        pred=features[:,:,4:-4:2,4:-4:2].float()
        tgt=target[:,:,4:-4:2,4:-4:2].float()
        scale=tgt.square().mean((0,2,3),keepdim=True).clamp_min(0.02)
        residual=(pred-tgt)/scale.sqrt()
        cross=(pred[::2]*pred[1::2]-tgt[::2]*tgt[1::2])/scale
        loss=F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=0.4)+0.35*cross.abs().mean()
        if not torch.isfinite(loss): raise ValueError(f"Nonfinite loss at {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(encoder.parameters(),2.0)
        optimizer.param_groups[0]["lr"]=a.lr*(0.25+0.75*(1+math.cos(math.pi*step/a.steps))/2)
        scaler.step(optimizer)
        scaler.update()
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=Path,default=Path("runs/pruned48/best.pt"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1500)
    p.add_argument("--lr",type=float,default=0.00018)
    p.add_argument("--seed",type=int,default=67)
    torch.set_num_threads(2)
    main(p.parse_args())
