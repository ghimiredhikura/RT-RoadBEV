"""Final recovery on the same training split with stereo-consistent augmentation."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from roadbev.network import Stereo, build_student, load_student, optimize_layout, prune_backbone
from training.training_data import Samples, CACHE
from training.train import objective, validate

def augment(images, indices, gt, mask, teacher, rng):
    # Mirror both camera images, the voxel columns, projection coordinates and supervision together.
    if rng.random() < 0.5:
        images = images.flip((-1,)).flip((1,))
        uv = indices.reshape(1,2,164,64,40).flip((1,3))
        indices = (uv//480*480 + 479-uv%480).flatten(2)
        gt,mask,teacher = gt.flip((-1,)),mask.flip((-1,)),teacher.flip((-1,))
    if rng.random() < 0.7:
        gain,offset = rng.uniform(0.9,1.1),rng.uniform(-0.06,0.06)
        images = (images*gain+offset).clamp(-1,1)
    return images,indices,gt,mask,teacher

def main(args):
    # Average consecutive late checkpoints via an exponential moving average.
    from copy import deepcopy
    torch.manual_seed(46)
    rng = np.random.default_rng(46)
    ds = Samples()
    soft = np.load(CACHE/"teacher-logits.npy",mmap_mode="r")
    model = load_student(args.start).eval()
    if args.width:
        reference = Stereo().feature_extraction
        prune_backbone(model.feature_extraction,args.width,args.ratio,reference)
        del reference
        model.width,model.ratio=args.width,args.ratio
        optimize_layout(model)
    # Preserve the 64 feature channels feeding the cost volume, including their scale.
    # A small strided sample avoids allocating a full-resolution loss tensor.
    full = optimize_layout(build_student(288,1)).eval()
    teacher_backbone = full.feature_extraction.requires_grad_(False)
    del full
    activations = {}
    def save_features(module, inputs, output):
        activations["student"] = output[:,:,::4,::4]
    ema = deepcopy(model).eval().requires_grad_(False)
    model.feature_extraction.register_forward_hook(save_features)
    params = list(model.parameters())
    avg = list(ema.parameters())
    opt = torch.optim.AdamW(params,lr=args.lr,weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda",init_scale=128)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"config.json").write_text(json.dumps({k:str(v) for k,v in vars(args).items()},indent=2))
    best = float("inf")
    def record(step):
        nonlocal best
        v = validate(ema,ds)
        print("Recovery validation",step,v,flush=True)
        with (args.out/"validation.csv").open("a",newline="") as f:
            writer=csv.writer(f)
            if step == 0:
                writer.writerow(["step","mae_cm","rmse_cm","bad_0_5_pct"])
            writer.writerow([step,*v])
        if v[0]<best:
            best=v[0]
            torch.save(dict(state=ema.state_dict(),width=model.width,ratio=model.ratio,step=step),args.out/"best.pt")
    record(0)
    step=0
    for epoch in range(args.epochs):
        for j in rng.permutation(len(ds.train)):
            step+=1
            phase=step/(args.epochs*len(ds.train))
            opt.param_groups[0]["lr"]=args.lr*(0.15+0.85*(1+math.cos(math.pi*phase))/2)
            frame,idx,gt,mask=ds.get(ds.train[j])
            target=torch.from_numpy(soft[j].copy()).cuda().unsqueeze(0)
            frame,idx,gt,mask,target=augment(frame,idx,gt,mask,target,rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                height,logits=model(frame,idx)
                with torch.no_grad():
                    tgt=teacher_backbone(frame.flatten(0,1).contiguous(memory_format=torch.channels_last))[:,:,::4,::4].float()
            loss=objective(height,logits,gt,mask,target,model.ele_values)
            scale=tgt.square().mean(dim=(0,2,3),keepdim=True).clamp_min(0.01)
            loss+=0.15*((activations.pop("student").float()-tgt).square()/scale).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite recovery loss at {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,3.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                torch._foreach_lerp_(avg,params,0.008)
            if step%544==0:record(step)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--lr",type=float,default=0.00009)
    p.add_argument("--width",type=int)
    p.add_argument("--ratio",type=float,default=0.42)
    torch.set_num_threads(2)
    main(p.parse_args())
