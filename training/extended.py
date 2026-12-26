"""Recover the compact model with disjoint extra training examples and fresh LiDAR labels."""
import argparse
import csv
import math
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from training.training_data import Samples,CACHE
from training.train import validate
from roadbev.network import load_student

def main(a):
    ds=Samples()
    extra=object.__new__(Samples)
    extra.data={k:np.load(CACHE/"extra"/(k+".npy"),mmap_mode="r") for k in ds.data}
    n=len(np.load(CACHE/"extra/frames.npy"))
    rng=np.random.default_rng(56)
    torch.manual_seed(56)
    model=load_student(a.start).eval()
    ema=deepcopy(model).eval().requires_grad_(False)
    params=list(model.parameters())
    averages=list(ema.parameters())
    opt=torch.optim.AdamW(params,lr=0.000018,weight_decay=0.0001)
    scaler=torch.amp.GradScaler("cuda",init_scale=64)
    a.out.mkdir(parents=True,exist_ok=False)
    best=float("inf")
    def record(step):
        nonlocal best
        v=validate(ema,ds)
        print("Extended validation",step,v,flush=True)
        with (a.out/"validation.csv").open("a",newline="") as f:
            w=csv.writer(f)
            if step==0:w.writerow(["step","mae_cm","rmse_cm","bad_0_5_pct"])
            w.writerow([step,*v])
        if v[0]<best:
            best=v[0]
            torch.save(dict(state=ema.state_dict(),width=model.width,ratio=model.ratio,step=step),a.out/"best.pt")
    record(0)
    total=a.epochs*(len(ds.train)+n)
    step=0
    for _ in range(a.epochs):
        for idx in rng.permutation(len(ds.train)+n):
            step+=1
            source,i=(ds,ds.train[idx]) if idx<len(ds.train) else (extra,idx-len(ds.train))
            images,indices,gt,mask=source.get(i)
            # Learn measured elevation with a soft bin target and robust continuous loss.
            y=gt[mask]
            pos=((19.75-y)*2).clamp(0,79)
            low=pos.long()
            opt.param_groups[0]["lr"]=a.lr*(0.12+0.88*(1+math.cos(math.pi*step/total))/2)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                height,logits=model(images,indices)
            logp=logits.permute(0,2,3,1)[mask].log_softmax(-1)
            ce=-torch.lerp(logp.gather(1,low[:,None]),logp.gather(1,(low+1).clamp(max=79)[:,None]),(pos-low)[:,None]).mean()
            loss=F.smooth_l1_loss(height[mask],y,beta=0.2)+0.25*ce
            if not torch.isfinite(loss):raise ValueError(f"Non-finite loss at {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():torch._foreach_lerp_(averages,params,0.003)
            if step%400==0 or step==total: record(step)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--lr",type=float,default=0.000025)
    torch.set_num_threads(2)
    main(p.parse_args())
