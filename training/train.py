"""Recover accuracy after physical pruning with metric supervision and distillation."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from roadbev.network import Stereo, build_student, load_student, optimize_layout, prune_backbone
from training.training_data import CACHE, Samples

@torch.inference_mode()
def validate(model, data):
    rows = []
    with torch.autocast("cuda", dtype=torch.float16):
        for i in data.val:
            images, indices, gt, valid = data.get(i)
            pred, _ = model(images, indices)
            errors = (pred[valid] - gt[valid]).abs()
            rows.append(torch.stack((errors.mean(), errors.square().mean().sqrt(),
                                     (errors > 0.5).float().mean()*100)))
    result = torch.stack(rows).mean(0).tolist()
    if not all(math.isfinite(x) for x in result):
        raise ValueError("Non-finite validation metric")
    return result

def objective(height, logits, gt, valid, teacher_logits, centers):
    # Both the ground truth and the continuous regression loss are in centimetres.
    y = gt[valid]
    coord = ((centers[0,0,0,0] - y) / 0.5).clamp(0, logits.shape[1]-1)
    lo = coord.long()
    hi = (lo + 1).clamp(max=logits.shape[1]-1)
    fraction = coord - lo
    logp = logits.permute(0,2,3,1)[valid].log_softmax(-1)
    targets = -torch.lerp(logp.gather(1,lo[:,None]), logp.gather(1,hi[:,None]), fraction[:,None]).mean()
    teacher = teacher_logits.float().softmax(1)
    kd = F.kl_div(logits.log_softmax(1), teacher, reduction="none").sum(1).mean()
    metric = F.smooth_l1_loss(height[valid], y, beta=0.25)
    return metric + 0.15*targets + 0.3*kd

def run(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    data = Samples()
    soft = np.load(CACHE/"teacher-logits.npy", mmap_mode="r")
    if a.start:
        model = load_student(a.start)
        if a.width > model.width or a.ratio > model.ratio:
            raise ValueError("Progressive pruning requires a smaller target architecture")
        reference = Stereo().feature_extraction
        prune_backbone(model.feature_extraction, a.width, a.ratio, reference)
        del reference
        model.width, model.ratio = a.width,a.ratio
    else:
        model = build_student(a.width, a.ratio)
    model = optimize_layout(model).eval()
    # Keep calibrated BN statistics and disable stochastic depth at batch size one.
    # eval() retains gradients for every trainable parameter.
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out/"validation.csv"
    if log.exists():
        raise FileExistsError(f"Use a new run directory ({log} exists)")
    params = vars(a).copy()
    params["out"] = str(a.out)
    (a.out/"config.json").write_text(json.dumps(params,indent=2))
    best = float("inf")
    def record(step):
        nonlocal best
        values = validate(model, data)
        print("Validation", step, values, flush=True)
        with log.open("a",newline="") as f:
            writer = csv.writer(f)
            if step == 0:
                writer.writerow(["step","mae_cm","rmse_cm","bad_0_5_pct"])
            writer.writerow([step, *values])
        if values[0] < best:
            best = values[0]
            torch.save(dict(state=model.state_dict(),width=a.width,ratio=a.ratio,step=step),a.out/"best.pt")
    record(0)
    total = a.epochs*len(data.train)
    step = 0
    for epoch in range(a.epochs):
        for j in rng.permutation(len(data.train)):
            step += 1
            phase = (step-1)/total
            rate = a.lr * min(1, step/32) * (0.12 + 0.88*(1+math.cos(math.pi*phase))/2)
            for group in opt.param_groups:
                group["lr"] = rate
            images, indices, gt, valid = data.get(data.train[j])
            target = torch.from_numpy(soft[j].copy()).cuda().unsqueeze(0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                height, logits = model(images, indices)
            loss = objective(height, logits, gt, valid, target, model.ele_values)
            if not torch.isfinite(loss):
                raise ValueError(f"Invalid loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            scaler.step(opt)
            scaler.update()
            if step%100 == 0:
                print("Step", step, "loss", round(loss.item(),3),flush=True)
            if step%a.interval == 0 or step == total:
                record(step)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--start",help="Optional larger retrained checkpoint for progressive pruning")
    p.add_argument("--ratio",type=float,default=0.75)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--lr",type=float,default=0.00012)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--interval",type=int,default=544)
    p.add_argument("--out",type=Path,required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
