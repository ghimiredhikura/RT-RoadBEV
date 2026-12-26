"""Recover pruned filters by regularized least squares on full-frame teacher activations."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from training.train import validate
from roadbev.network import build_student,load_student,optimize_layout
from training.training_data import Samples

def layers(net):
    enc=net.feature_extraction
    items={f"{stage}.{j}":unit.block[-1][0] for stage in ("l2","l3","l4")
           for j,unit in enumerate(getattr(enc,stage))}
    items["fusion3"]=enc.final_conv[2][0]
    items["fusion1"]=enc.final_conv[4]
    return items

@torch.no_grad()
def main(a):
    torch.set_num_threads(2)
    rng=np.random.default_rng(264)
    ds=Samples()
    net=load_student(a.start).eval()
    full=optimize_layout(build_student(288,1)).eval()
    if net.subpixel:ds.data["indices"]=np.load("cache/subpixel.npy",mmap_mode="r")
    a.out.mkdir(parents=True,exist_ok=False)
    targets={}
    sites={}
    accum={}
    def teacher_hook(key):
        def hook(mod,inputs,output):
            _,_,h,w=output.shape
            y=torch.tensor(rng.integers(1,h-1,384),device="cuda")
            x=torch.tensor(rng.integers(1,w-1,384),device="cuda")
            sites[key]=y,x
            targets[key]=output[:,:,y,x].transpose(1,2).reshape(-1,output.shape[1]).float()
        return hook
    def student_hook(key):
        def hook(mod,inputs,output):
            y,x=sites[key]
            features=inputs[0]
            radius=mod.kernel_size[0]//2
            patches=torch.stack([features[:,:,y+dy,x+dx] for dy in range(-radius,radius+1)
                                 for dx in range(-radius,radius+1)],dim=2)
            samples=patches.permute(0,3,1,2).reshape(-1,mod.weight[0].numel()).float()
            residual=targets[key]-output[:,:,y,x].transpose(1,2).reshape_as(targets[key]).float()
            with torch.autocast("cuda",enabled=False):
                cov,cross=accum[key]
                cov.addmm_(samples.T,samples)
                cross.addmm_(samples.T,residual)
        return hook
    log=a.out/"validation.csv"
    best=float("inf")
    def record(epoch):
        nonlocal best
        scores=validate(net,ds)
        print("Filter reconstruction",epoch,scores,flush=True)
        with log.open("a",newline="") as f:
            w=csv.writer(f)
            if epoch==0:w.writerow(["pass","mae_cm","rmse_cm","bad_0_5_pct"])
            w.writerow([epoch,*scores])
        if scores[0]<best:
            best=scores[0]
            torch.save(dict(state=net.state_dict(),width=net.width,ratio=net.ratio,step=epoch,
                            dense_readout=net.dense_readout,subpixel=net.subpixel),a.out/"best.pt")
    record(0)
    student=layers(net)
    for epoch in range(1,5):
        handles=[]
        for key,target in layers(full).items():
            mod=student[key]
            dim=mod.weight[0].numel()
            accum[key]=(torch.zeros(dim,dim,device="cuda"),torch.zeros(dim,mod.out_channels,device="cuda"))
            handles.append(target.register_forward_hook(teacher_hook(key)))
            handles.append(mod.register_forward_hook(student_hook(key)))
        for i in rng.choice(ds.train,96,replace=False):
            pair=torch.from_numpy(ds.data["images"][i].copy()).cuda().float().div_(127.5).sub_(1)
            pair=pair.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda",dtype=torch.float16):
                full.feature_extraction(pair)
                net.feature_extraction(pair)
        for handle in handles:handle.remove()
        for key,mod in student.items():
            cov,cross=accum[key]
            cov.diagonal().add_(0.04*cov.diagonal().mean().clamp_min(1e-3))
            step=torch.linalg.solve(cov,cross).T.reshape_as(mod.weight)
            mod.weight.add_(step,alpha=.45)
        record(epoch)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args())
