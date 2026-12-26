"""Adapt compact encoder normalization statistics to training stereo pairs."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from training.train import validate
from roadbev.network import load_student
from training.training_data import Samples,CACHE

@torch.inference_mode()
def main(a):
    torch.set_num_threads(2)
    data=Samples()
    net=load_student(a.start).eval()
    if net.subpixel:data.data["indices"]=np.load(CACHE/"subpixel.npy",mmap_mode="r")
    norms={k:v for k,v in net.feature_extraction.named_modules() if isinstance(v,torch.nn.BatchNorm2d)}
    old={k:(v.running_mean.clone(),v.running_var.clone()) for k,v in norms.items()}
    stats={}
    def hook(name):
        def collect(module,args):
            # Equal weight for full-sized frames; subsample only the spatial dimensions.
            x=args[0][:,:,::4,::4].float()
            v,m=torch.var_mean(x,dim=(0,2,3),unbiased=False)
            if name not in stats:stats[name]=[torch.zeros_like(m),torch.zeros_like(v)]
            stats[name][0]+=m
            stats[name][1]+=v+m.square()
        return collect
    handles=[bn.register_forward_pre_hook(hook(k)) for k,bn in norms.items()]
    n=192
    for i in np.random.default_rng(304).choice(data.train,n,replace=False):
        x=torch.from_numpy(data.data["images"][i].copy()).cuda().float()/127.5-1
        with torch.autocast("cuda",dtype=torch.float16):net.feature_extraction(x.contiguous(memory_format=torch.channels_last))
    for h in handles:h.remove()
    a.out.mkdir(parents=True,exist_ok=False)
    best=float("inf")
    original=torch.load(a.start,map_location="cpu",weights_only=True)
    with (a.out/"validation.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["blend","mae_cm","rmse_cm","bad_0_5_pct"])
        for blend in (0,.025,.1,.25,.5):
            for k,bn in norms.items():
                m,v=old[k]
                m1,m2=stats[k]
                mean=torch.lerp(m,m1/n,blend)
                second=torch.lerp(v+m.square(),m2/n,blend)
                bn.running_mean.copy_(mean)
                bn.running_var.copy_((second-mean.square()).clamp_min(1e-7))
            scores=validate(net,data)
            print("Encoder normalization",blend,scores,flush=True)
            w.writerow([blend,*scores]);f.flush()
            if scores[0]<best:
                best=scores[0]
                torch.save(dict(original,state=net.state_dict(),normalization_blend=blend),a.out/"best.pt")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args())
