"""Independent RSRD-dense frames with elevation labels rebuilt from raw LiDAR."""
import pickle
from pathlib import Path
import numpy as np
import torch
from roadbev.dataset import RSRD

def read_xyz(path):
    with path.open("rb") as f:
        header = {}
        for line in f:
            parts = line.decode("ascii").split()
            if parts and parts[0] != "#":
                header[parts[0]] = parts[1:]
            if parts[:1] == ["DATA"]:
                break
        if (header["FIELDS"] != ["x","y","z"] or header["DATA"] != ["binary"]
            or header["TYPE"] != ["F"]*3 or header["SIZE"] != ["4"]*3):
            raise ValueError(f"Unsupported point format in {path}")
        return np.fromfile(f,dtype="<f4").reshape(int(header["POINTS"][0]),3)

def elevation(ds, row, path):
    calib = ds.get_lidar2cam(row["time"])
    rotation = ds.get_RT_lidar(row)
    pitch, roll, _ = ds.matrix2euler(calib["R"] @ np.linalg.inv(rotation))
    pitch -= 1.5708
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    rx = np.array([[1,0,0],[0,cp,sp],[0,-sp,cp]], dtype=np.float32)
    rz = np.array([[cr,0,sr],[-sr,cr,0],[0,0,1]], dtype=np.float32)
    xyz = read_xyz(path).astype(np.float64)
    xyz = (xyz @ calib["R"].T + calib["T"].ravel()) @ (rx @ rz).T
    x,y,z = xyz.T
    xmin,xmax = ds.roi_x.tolist()
    zmin,zmax = ds.roi_z.tolist()
    good = (x>=xmin)&(x<xmax)&(z>=zmin)&(z<zmax)&(y>=0.5)&(y<=1.5)
    dx,_,dz = ds.grid_res.tolist()
    ix = ((x[good]-xmin)/dx).astype(int).clip(0,63)
    iz = (163-((z[good]-zmin)/dz).astype(int)).clip(0,163)
    bins = iz*64+ix
    count = np.bincount(bins,minlength=164*64)
    weighted = np.bincount(bins,weights=100*y[good],minlength=len(count))
    mask = count>0
    grid = np.zeros(len(count), np.float32)
    grid[mask] = ds.base_height*100 - weighted[mask]/count[mask]
    return torch.from_numpy(grid.reshape(164,64)), torch.from_numpy(mask.reshape(164,64))

class DenseHoldout(RSRD):
    def __init__(self, root):
        super().__init__(False,True,2,root)
        self.root = Path(root)
        paper_test = {item["time"] for item in self.data_all}
        self.load_dataset_names(str(self.root/"filenames/train"))
        paper_train = {item["time"] for item in self.data_all}
        self.load_dataset_names(str(self.root/"info_rsrd_dense/rsrd_dense_test"))
        # One released pose was moved one folder up in the local dataset mirror.
        extra = self.root/"info_rsrd_dense/20230408045317.200.pkl"
        times = {item["time"] for item in self.data_all}
        if extra.exists() and extra.stem not in times:
            with extra.open("rb") as f:
                self.data_all.append(pickle.load(f))
        self.data_all.sort(key=lambda item:item["time"])
        self.rows = {item["time"]:item for item in self.data_all}
        if len(self.rows)!=296 or self.rows.keys() & (paper_train|paper_test):
            raise ValueError("Expected 296 distinct holdout timestamps outside the paper splits")
        self.data_path = str(self.root/"RSRD-dense/test")
        self.data_all = [dict(row,path="") for row in self.data_all]

    def get_gt_preprocessed(self, stamp):
        return elevation(self, self.rows[stamp], Path(self.data_path)/"pcd"/(stamp+".pcd"))

    def __getitem__(self, index):
        left,right,gt,mask,lp,rp,stamp = super().__getitem__(index)
        # One pose projects a few lowest voxels one row outside the image.
        # Use border replication for the network and omit affected ground cells from scoring.
        mask = mask.bool().clone()
        for uv in (lp,rp):
            u,v = uv
            bounds = (u>=0)&(u<480)&(v>=0)&(v<264)
            mask &= bounds.reshape(164,64,40).all(dim=2)
            u.clamp_(0,479)
            v.clamp_(0,263)
        return left,right,gt,mask,lp,rp,stamp
