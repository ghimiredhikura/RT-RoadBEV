"""Estimate one road elevation map from rectified stereo images, calibration and pose."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from roadbev.dataset import RSRD
from roadbev.network import load_student
from roadbev.runtime import Deployment

def image_tensor(path):
    with Image.open(path) as im:
        if im.width < 960 or im.height < 528:
            raise ValueError("Expected rectified half-resolution RSRD camera images, at least 960 x 528")
        rgb = np.asarray(im.convert("RGB").crop((0,0,960,528))).copy()
    return torch.from_numpy(rgb).permute(2,0,1).float().div_(127.5).sub_(1)

def projection_indices(calib, pose, subpixel=0):
    # Same coordinate convention and attitude compensation as the released loader.
    geom = RSRD.horizontal_grid(164,64,torch.tensor([0.03,0.01,0.03]),torch.tensor([-1,0.92]),torch.tensor([2.16,7.08]))
    grid = RSRD.voxel_grid(geom,40,torch.tensor(0.01),1.1,0.2)
    k = torch.from_numpy(calib["K"].astype(np.float32)/2)
    k[2,2] = 1
    params = dict(R=calib["R"].astype(np.float32),B=float(np.asarray(calib["B"]).item())/1000,K_feat_T=k)
    if subpixel:
        from roadbev.subpixel import encode
        return encode(RSRD.project(grid,params,pose,continuous=True))[None]
    offsets = []
    for u,v in RSRD.project(grid,params,pose):
        if (u<0).any() or (u>=480).any() or (v<0).any() or (v>=264).any():
            raise ValueError("Road volume falls outside calibrated camera field of view")
        offsets.append((v*480+u).int())
    return torch.stack(offsets)[None]

def frame_inputs(root, stamp, subpixel):
    """Read a paper-split stereo pair and its recorded pose without using LiDAR labels."""
    ds = RSRD(False, True, 2, root)
    row = next((r for r in ds.data_all if r["time"] == stamp), None)
    if row is None:
        raise ValueError(f"{stamp} is absent from the paper test frame list")
    frame_dir = Path(ds.data_path) / row["path"].split("/")[-1]
    images = torch.stack([image_tensor(frame_dir / side / (stamp + ".jpg"))
                          for side in ("left_half", "right_half")])
    calib = ds.get_lidar2cam(stamp)
    raw = dict(K=calib["K"], R=calib["R"], B=calib["B"]*1000)
    return images, projection_indices(raw,row,subpixel)

@torch.inference_mode()
def main(args):
    if not torch.cuda.is_available():
        raise SystemExit("RT-RoadBEV requires a CUDA-enabled PyTorch installation and NVIDIA GPU.")
    model = load_student(args.weights).eval()
    subpixel=getattr(model,"subpixel",0)
    if args.fused:
        model = Deployment(model).eval()
    if args.data is not None:
        images, indices = frame_inputs(args.data,args.frame,subpixel)
    else:
        images = torch.stack((image_tensor(args.left),image_tensor(args.right)))
        with np.load(args.calib,allow_pickle=False) as calib:
            indices = projection_indices(calib,dict(pitch=args.pitch,roll=args.roll,yaw=args.yaw),subpixel)
    with torch.autocast("cuda", dtype=torch.float16):
        heights,_ = model(images[None].cuda(),indices.cuda())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.save(args.out,heights[0].cpu().numpy())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,default=Path("weights/rt-roadbev-61p5.pt"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,help="RSRD data root")
    p.add_argument("--frame",help="Timestamp from the paper test split")
    for key in ["left","right","calib"]:
        p.add_argument("--"+key,type=Path)
    for key in ["pitch","roll","yaw"]:
        p.add_argument("--"+key,type=float)
    p.add_argument("--fused",action="store_true")
    torch.set_num_threads(2)
    args=p.parse_args()
    manual=[args.left,args.right,args.calib,args.pitch,args.roll,args.yaw]
    if args.data is not None or args.frame is not None:
        if args.data is None or args.frame is None or any(v is not None for v in manual):
            p.error("Supply --data and --frame together, or use the calibrated image-pair options.")
    elif any(v is None for v in manual):
        p.error("Supply --data and --frame, or --left, --right, --calib, --pitch, --roll and --yaw.")
    main(args)
