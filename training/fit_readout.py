"""Fit height-bin calibration on training drives, then bake it into the 80 fixed inference constants."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from training.training_data import CACHE,Samples
from roadbev.network import load_student

@torch.inference_mode()
def main(a):
    torch.set_num_threads(2)
    rng=np.random.default_rng(181)
    data=Samples()
    net=load_student(a.start).eval()
    if net.subpixel:data.data["indices"]=np.load(CACHE/"subpixel.npy",mmap_mode="r")
    centers=net.ele_values.flatten()
    # Piecewise-linear bias with nine knots shared across the 40 cm output range.
    knots=torch.linspace(-20,20,9,device="cuda")
    basis=(1-(centers[:,None]-knots[None]).abs()/5).clamp_min(0)
    # A second basis adjusts the residual periodic in height introduced by the 2-voxel stride.
    freq=torch.pi*centers
    basis=torch.cat([basis,freq.sin()[:,None],freq.cos()[:,None]],1)
    def sample(i):
        x,idx,gt,mask=data.get(i)
        with torch.autocast("cuda",dtype=torch.float16):
            h,logits=net(x,idx)
        prob=logits.softmax(1).permute(0,2,3,1)[mask]
        return prob@basis,(gt-h)[mask]
    feats=[];labels=[]
    for i in data.train:
        feat,y=sample(i)
        idx=torch.from_numpy(rng.choice(len(y),384,replace=len(y)<384)).cuda()
        feats.append(feat[idx])
        labels.append(y[idx])
    X=torch.cat(feats)
    y=torch.cat(labels)
    dim=X.shape[1]
    delta=torch.zeros(dim,device="cuda")
    penalty=0.0008*len(y)*torch.eye(dim,device="cuda")
    for _ in range(8):
        weights=(X@delta-y).abs().clamp_min(.15).reciprocal()
        Xt=X.T*weights
        delta=torch.linalg.solve(Xt@X+penalty,Xt@y)
    correction=(basis@delta).clamp(-1,1)
    # Use a monotone mapping; adjacent output bins must not change order.
    corrected=torch.cummin(centers+correction,0).values
    correction=corrected-centers
    saved=torch.load(a.start,map_location="cpu",weights_only=True)
    scales=(0,.25,.5,1)
    rows=[]
    for i in data.val:
        x,idx,g,m=data.get(i)
        with torch.autocast("cuda",dtype=torch.float16):h,l=net(x,idx)
        pred=(l.softmax(1)*correction[None,:,None,None]).sum(1)
        rows.append([(h[m]+k*pred[m]-g[m]).abs().mean().item() for k in scales])
    means=np.mean(rows,0)
    k=scales[means.argmin()]
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"validation.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["scale","mae_cm"]);w.writerows(zip(scales,means))
    saved["height_centers"]=(centers+correction*k).cpu()
    torch.save(saved,a.out/"best.pt")
    print("Readout validation",means,"scale",k,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args())
