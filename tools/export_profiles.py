"""Export two road profiles for the bilingual interactive case study."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from roadbev.dataset import RSRD
from roadbev.network import load_student
from roadbev.runtime import Deployment
from tools.benchmark import stereo_input
from roadbev.subpixel import addresses

FRAMES = ["20230408023811.400", "20230408040436.000"]
COLUMNS = list(range(7,58,5))

@torch.inference_mode()
def main(args):
    ds = RSRD(False,True,2,args.data)
    model = Deployment(load_student(args.weights).eval()).eval() if args.weights else None
    args.out.mkdir(parents=True,exist_ok=True)
    frames = []
    for stamp in FRAMES:
        i = next(i for i,r in enumerate(ds.data_all) if r["time"] == stamp)
        sample = ds[i]
        left,_,gt,mask,uv,_,_ = sample
        gt = gt.numpy()
        valid = mask.numpy().astype(bool) & (np.abs(gt)<20)
        uv = uv.numpy().reshape(2,164,64,40)
        if model is None:
            pred = np.load(args.results/(stamp+".npy"))
        else:
            with torch.autocast("cuda",dtype=torch.float16):
                images,index=stereo_input(sample)
                if getattr(model.model,"subpixel",0):
                    index=addresses(ds,ds.data_all[i])[None].cuda()
                height,_ = model(images,index)
            pred = height[0].cpu().numpy()
        rgb = ((left.permute(1,2,0).numpy()+1)*127.5).round().astype(np.uint8)
        Image.fromarray(rgb).resize((720,396),Image.Resampling.LANCZOS).save(args.out/(stamp+".webp"),quality=82)
        tracks = []
        def projected_column(c):
            # Nearest vertical voxel for the estimated surface in each column.
            layer = np.rint(19.5-pred[:,c]).astype(int).clip(0,39)
            return uv[:,np.arange(164),c,layer].T[::-1]*2
        for c in COLUMNS:
            xy = projected_column(c)
            tracks.append(dict(lateral=round(-1+(c+0.5)*0.03,3),
                               pred=np.round(pred[::-1,c].astype(float),2).tolist(),
                               lidar=[round(float(v),2) if m else None for v,m in zip(gt[::-1,c],valid[::-1,c])],
                               pixels=xy.tolist()))
        outline=np.concatenate((projected_column(0)[::4],projected_column(0)[-1:],
                                projected_column(63)[-1:],projected_column(63)[::4][::-1]))
        frames.append(dict(stamp=stamp,tracks=tracks,outline=outline.tolist()))
    (args.out/"profiles.js").write_text("window.roadProfiles="+json.dumps(frames,separators=(",",":"))+";\n")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--results",type=Path)
    source.add_argument("--weights",type=Path)
    p.add_argument("--out",type=Path,required=True)
    torch.set_num_threads(2)
    main(p.parse_args())
