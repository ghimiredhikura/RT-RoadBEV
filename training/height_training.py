"""Retrain a fixed compact network under virtual shifts of the road reference plane."""
import argparse
import csv
import math
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from training.train import objective, validate
from roadbev.network import load_student
from training.training_data import Samples, CACHE

def shift_reference(index, gt, valid, target, shift):
    # Voxel depth bins run downward in 1 cm steps; output height bins are spaced by 0.5 cm.
    # Moving the origin by k cells adds k cm to the height label for the same physical road.
    vertical = (torch.arange(40,device=index.device)+shift[...,None]).clamp(0,39)
    index=index.reshape(1,2,164,64,40).gather(-1,vertical[None,None].expand(1,2,-1,-1,-1)).flatten(2)
    gt=gt+shift
    classes=torch.arange(80,device=index.device)[:,None,None]+2*shift
    inside=(classes>=0)&(classes<80)
    target=target.gather(1,classes.clamp(0,79)[None]).masked_fill(~inside[None],-100)
    return index,gt,valid & (gt.abs()<18),target

def main(a):
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    data=Samples()
    soft=np.load(CACHE/"teacher-logits.npy",mmap_mode="r")
    model=load_student(a.start).eval()
    assert sum(p.numel() for p in model.parameters())==2566466
    ema=deepcopy(model).eval().requires_grad_(False)
    params=list(model.parameters())
    averaged=list(ema.parameters())
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0.0001)
    scaler=torch.amp.GradScaler("cuda",init_scale=64)
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    best=math.inf
    def record(step):
        nonlocal best
        v=validate(ema,data)
        print("Plane validation",step,v,flush=True)
        with (out/"validation.csv").open("a",newline="") as f:
            w=csv.writer(f)
            if step==0:w.writerow(["step","mae_cm","rmse_cm","bad_0_5_pct"])
            w.writerow([step,*v])
        if v[0]<best:
            best=v[0]
            torch.save(dict(state=ema.state_dict(),ratio=model.ratio,width=model.width,step=step),out/"best.pt")
    record(0)
    lateral=torch.linspace(-1,1,64,device="cuda")[None,:]
    longitudinal=torch.linspace(1,-1,164,device="cuda")[:,None]
    opt.zero_grad(set_to_none=True)
    for step in range(1,a.steps+1):
        j=rng.integers(len(data.train))
        images,idx,gt,mask=data.get(data.train[j])
        target=torch.from_numpy(soft[j].copy()).cuda()[None]
        if rng.random()<0.8:
            offset,tilt,bank=rng.uniform([-4,-2,-1.5],[4,2,1.5])
            shift=(offset+tilt*longitudinal+bank*lateral).round().long()
            idx,gt,mask,target=shift_reference(idx,gt,mask,target,shift)
        if rng.random()<0.5:
            # Flip only the voxel columns and labels. Each ray still reads its correct image feature.
            idx=idx.reshape(1,2,164,64,40).flip([3]).flatten(2)
            gt,mask,target=gt.flip([-1]),mask.flip([-1]),target.flip([-1])
        with torch.autocast("cuda",dtype=torch.float16):
            h,logits=model(images,idx)
        loss=objective(h,logits,gt,mask,target,model.ele_values)
        if not loss.isfinite():raise ValueError(f"Invalid loss at {step}")
        scaler.scale(loss/4).backward()
        if step%4==0:
            opt.param_groups[0]["lr"]=a.lr*(0.2+0.8*(1+math.cos(math.pi*step/a.steps))/2)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():torch._foreach_lerp_(averaged,params,0.025)
        if step%320==0 or step==a.steps:record(step)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--steps",type=int,default=1600)
    p.add_argument("--lr",type=float,default=0.00006)
    p.add_argument("--seed",type=int,default=73)
    torch.set_num_threads(2)
    main(p.parse_args())
