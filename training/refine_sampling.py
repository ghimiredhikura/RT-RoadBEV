"""Select projection/readout on training validation drives, then fine-tune the compact model."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from training.train import validate, objective
from training.training_data import Samples, CACHE
from roadbev.network import load_student

def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(81)
    rng = np.random.default_rng(81)
    data = Samples()
    old = data.data["indices"]
    precise = np.load(CACHE/"subpixel.npy",mmap_mode="r")
    target=np.load(CACHE/"teacher-logits.npy",mmap_mode="r")
    model=load_student(a.start).eval()
    if sum(p.numel() for p in model.parameters())!=2566466:
        raise ValueError("Expected 61.5% pruned network")
    a.out.mkdir(parents=True,exist_ok=False)
    best=float("inf")
    def record(net,step):
        nonlocal best
        scores=validate(net,data)
        print("Sampling validation",step,net.subpixel,net.dense_readout,scores,flush=True)
        with (a.out/"validation.csv").open("a",newline="") as f:
            csv.writer(f).writerow([step,net.subpixel,net.dense_readout,*scores])
        if scores[0]<best:
            best=scores[0]
            torch.save(dict(state=net.state_dict(),width=net.width,ratio=net.ratio,step=step,
                            subpixel=net.subpixel,dense_readout=net.dense_readout),a.out/"best.pt")
    (a.out/"validation.csv").write_text("step,subpixel,dense_readout,mae_cm,rmse_cm,bad_0_5_pct\n")
    for blend in (0,0.5,1):
        data.data["indices"]=precise if blend else old
        for dense in (False,True):
            model.subpixel,model.dense_readout=blend,dense
            record(model,0)
    model=load_student(a.out/"best.pt").eval()
    data.data["indices"]=precise if model.subpixel else old
    ema=deepcopy(model).requires_grad_(False)
    # Restrict updates to the last filters. Preserve the encoder's calibrated stereo features.
    model.requires_grad_(False)
    model.ele_head.layer1[-3:].requires_grad_(True)
    params=[p for p in model.parameters() if p.requires_grad]
    avg=[p for (name,p) in ema.named_parameters() if model.get_parameter(name).requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-5)
    scale=torch.amp.GradScaler("cuda",init_scale=64)
    opt.zero_grad(set_to_none=True)
    for step in range(1,a.steps+1):
        j=rng.integers(len(data.train))
        x,idx,g,m=data.get(data.train[j])
        t=torch.from_numpy(target[j].copy()).cuda()[None]
        with torch.autocast("cuda",dtype=torch.float16):
            h,logits=model(x,idx)
        loss=objective(h,logits,g,m,t,model.ele_values)
        if not loss.isfinite():raise ValueError("Non-finite loss")
        scale.scale(loss/4).backward()
        if step%4==0:
            scale.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1.)
            scale.step(opt)
            scale.update()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():torch._foreach_lerp_(avg,params,0.04)
        if step%200==0 or step==a.steps:record(ema,step)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1000)
    main(p.parse_args())
