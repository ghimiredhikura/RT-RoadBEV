"""Fixed-point projection addresses for centre-aligned bilinear stereo sampling."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from roadbev.dataset import RSRD

def addresses(geom, row):
    calib = geom.get_lidar2cam(row["time"])
    return encode(RSRD.project(geom.voxel_centers, calib, row, continuous=True))

def encode(uv):
    # Preserve 1/32-pixel coordinates. Decoding offsets them relative to the
    # centre of each original floor bin.
    packed = []
    for coord in uv:
        x, y = (coord * 32).floor().int()
        packed.append(x.clamp(0,480*32-1) | (y.clamp(0,264*32-1) << 14))
    return torch.stack(packed)

def sample_features(features, indices, blend):
    addr = indices.flatten(0,1)
    qx, qy = addr & 16383, addr >> 14
    def coordinate(q):
        return (q >> 5).float() + (((q & 31).float()+0.5)/32 - 0.5)*blend
    x = coordinate(qx) * (2/479) - 1
    y = coordinate(qy) * (2/263) - 1
    grid = torch.stack((x,y),-1).reshape(len(addr),164,64*40,2)
    # Keep coordinates in FP32; FP16 loses subpixel precision near the image edges.
    with torch.autocast(features.device.type,enabled=False):
        return F.grid_sample(features.float(), grid, padding_mode="border",
                             align_corners=True).to(features.dtype)

def prepare(root, dest):
    ds = RSRD(True, True, 2, root)
    split = np.load(dest.parent/"split.npz")
    assert [r["time"] for r in ds.data_all] == split["frames"].tolist()
    temp = dest.with_suffix(".partial.npy")
    mmap = np.lib.format.open_memmap(temp, mode="w+", dtype=np.int32,
                                     shape=(len(ds),2,164*64*40))
    for i,row in enumerate(ds.data_all):
        mmap[i] = addresses(ds,row).numpy()
    mmap.flush()
    del mmap
    os.replace(temp,dest)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("cache/subpixel.npy"))
    a=p.parse_args()
    torch.set_num_threads(2)
    prepare(a.data,a.out)
