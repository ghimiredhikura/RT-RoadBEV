"""Distill predictions across translated stereo pairs, with validation-selected inference."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from roadbev.network import load_student
from training.training_data import Samples,CACHE
from roadbev.view_shift import PHASES,translate

def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(134)
    rng=np.random.default_rng(134)
    ds=Samples()
    net=load_student(a.start).eval()
    if net.subpixel:ds.data["indices"]=np.load(CACHE/"subpixel.npy",mmap_mode="r")
    a.out.mkdir(parents=True,exist_ok=False)
    ema=deepcopy(net).requires_grad_(False)
    teacher=deepcopy(net).requires_grad_(False)
    # Adapt only the final fusion filter and output filter at a low rate.
    net.requires_grad_(False)
    net.feature_extraction.final_conv[-1].requires_grad_(True)
    net.ele_head.layer1[-1].requires_grad_(True)
    params=[p for p in net.parameters() if p.requires_grad]
    avg=[p for name,p in ema.named_parameters() if net.get_parameter(name).requires_grad]
    opt=torch.optim.AdamW(params,lr=2e-5)
    scaler=torch.amp.GradScaler("cuda",init_scale=64)
    best=float("inf")
    def record(step):
        nonlocal best
        rows=[]
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            for i in ds.val:
                x,idx,g,m=ds.get(i)
                pred=[ema(*translate(x,idx,dx,dy,ema.subpixel))[0] for dx,dy in PHASES]
                rows.append([((torch.stack(pred[:n]).mean(0)[m]-g[m]).abs().mean()).item() for n in (1,2,4)])
        means=np.mean(rows,axis=0)
        print("Phase validation",step,means,flush=True)
        with (a.out/"validation.csv").open("a",newline="") as f:
            w=csv.writer(f)
            if step==0:w.writerow(["step","one_view_cm","two_views_cm","four_views_cm"])
            w.writerow([step,*means])
        for n,score in zip((1,2,4),means):
            if score<best:
                best=score
                torch.save(dict(state=ema.state_dict(),width=net.width,ratio=net.ratio,step=step,
                                subpixel=net.subpixel,dense_readout=net.dense_readout,
                                phases=n),a.out/"best.pt")
            if n==1:
                one=a.out/"single.pt"
                if not one.exists() or score<record.single:
                    record.single=score
                    torch.save(dict(state=ema.state_dict(),width=net.width,ratio=net.ratio,step=step,
                                    subpixel=net.subpixel,dense_readout=net.dense_readout),one)
    record(0)
    for step in range(1,a.steps+1):
        x,idx,g,m=ds.get(rng.choice(ds.train))
        dx,dy=rng.integers(-4,5,2).tolist()
        with torch.autocast("cuda",dtype=torch.float16):
            with torch.no_grad():
                p0=teacher(x,idx)[0]
                p1=teacher(*translate(x,idx,dx,dy,net.subpixel))[0]
            h,_=net(x,idx)
        loss=F.smooth_l1_loss(h[m],g[m],beta=0.25)+0.6*F.smooth_l1_loss(h,(p0+p1)*.5,beta=.12)
        if not loss.isfinite():raise ValueError("Nonfinite loss")
        scaler.scale(loss/4).backward()
        if step%4==0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1.)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():torch._foreach_lerp_(avg,params,0.08)
        if step%240==0 or step==a.steps:record(step)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=480)
    main(p.parse_args())
