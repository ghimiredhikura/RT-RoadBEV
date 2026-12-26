"""Fine-tune stereo matching on date-balanced pairs using a frozen teacher."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from training.train import validate
from roadbev.network import load_student, build_student, optimize_layout
from training.training_data import Samples,CACHE

def main(a):
    rng=np.random.default_rng(87)
    torch.manual_seed(87)
    torch.set_num_threads(2)
    ds=Samples()
    names=np.load(CACHE/"split.npz")["frames"]
    days=np.asarray([n[:8] for n in names])
    by_day=[ds.train[days[ds.train]==day] for day in np.unique(days[ds.train])]
    net=load_student(a.start).eval()
    teacher=optimize_layout(build_student(288,1)).eval().requires_grad_(False)
    old_indices=ds.data["indices"]
    if net.subpixel:ds.data["indices"]=np.load(CACHE/"subpixel.npy",mmap_mode="r")
    a.out.mkdir(parents=True,exist_ok=False)
    ema=deepcopy(net).requires_grad_(False)
    net.ele_head.requires_grad_(False)
    params=list(net.feature_extraction.parameters())
    opt=torch.optim.AdamW(params,lr=1.2e-5,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",init_scale=64)
    best=float("inf")
    for step in range(a.steps+1):
        if step%256==0 or step==a.steps:
            scores=validate(ema,ds)
            print("Balanced validation",step,scores,flush=True)
            with (a.out/"validation.csv").open("a",newline="") as f:
                w=csv.writer(f)
                if step==0:w.writerow(["step","mae_cm","rmse_cm","bad_0_5_pct"])
                w.writerow([step,*scores])
            if scores[0]<best:
                best=scores[0]
                torch.save(dict(state=ema.state_dict(),width=net.width,ratio=net.ratio,step=step,
                                subpixel=net.subpixel,dense_readout=net.dense_readout),a.out/"best.pt")
        if step==a.steps:break
        # Mix uniform-date and uniform-frame draws. Preserve the majority scenes too.
        group=by_day[rng.integers(len(by_day))] if step%2==0 else ds.train
        i=rng.choice(group)
        x,idx,g,m=ds.get(i)
        original=torch.from_numpy(old_indices[i].copy()).cuda()[None] if net.subpixel else idx
        with torch.autocast("cuda",dtype=torch.float16):
            with torch.no_grad():t,tl=teacher(x,original)
            h,l=net(x,idx)
        y=g[m]
        loss=(F.smooth_l1_loss(h[m],y,beta=.25)+1.25*F.smooth_l1_loss(h,t,beta=.25)
              +.4*F.kl_div(l.log_softmax(1),tl.softmax(1),reduction="none").sum(1).mean())
        if not loss.isfinite():raise ValueError("Invalid loss")
        scaler.scale(loss/4).backward()
        if (step+1)%4==0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1.)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():torch._foreach_lerp_(list(ema.feature_extraction.parameters()),params,.025)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=768)
    main(p.parse_args())
