"""Fit a temperature to the elevation posterior using only held-out training folders."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from training.training_data import Samples
from roadbev.network import load_student

@torch.inference_mode()
def main(a):
    ds=Samples()
    model=load_student(a.weights).eval()
    temps=[0.7,0.85,1.0,1.15,1.3,1.5]
    rows=[]
    with torch.autocast("cuda",dtype=torch.float16):
        for i in ds.val:
            x,idx,g,m=ds.get(i)
            _,logits=model(x,idx)
            trial=[]
            for t in temps:
                height=((logits/t).softmax(1)*model.ele_values).sum(1)
                trial.append((height[m]-g[m]).abs().mean().item())
            rows.append(trial)
    values=np.mean(rows,axis=0)
    out=dict(temperatures=temps,mae_cm=values.tolist(),temperature=temps[values.argmin()])
    print(json.dumps(out))
    a.output.write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    torch.set_num_threads(2)
    main(p.parse_args())
