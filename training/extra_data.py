"""Prepare additional labelled training pairs, excluding evaluation timestamps and neighbours."""
import argparse
from datetime import datetime
from pathlib import Path
import pickle
import numpy as np
import torch
from roadbev.dataset import RSRD
from roadbev.holdout import DenseHoldout, elevation

def sec(stamp):
    return datetime.strptime(stamp,"%Y%m%d%H%M%S.%f").timestamp()

class Extra(RSRD):
    def __init__(self,root):
        super().__init__(True,True,2,root)
        original={r["time"] for r in self.data_all}
        validation={"2023-04-08-03-15-19","2023-04-09-02-20-51"}
        block={r["time"] for r in self.data_all if r["path"].split("/")[-1] in validation}
        self.load_dataset_names(str(root/"filenames/test"))
        block.update(r["time"] for r in self.data_all)
        dense=DenseHoldout(root)
        block.update(dense.rows)
        blocked=np.sort([sec(s) for s in block])
        self.load_dataset_names(str(root/"info_rsrd_dense/rsrd_dense_train"))
        self.data_all=[r for r in self.data_all if r["time"] not in original
                       and r["path"].split("/")[-1] not in validation
                       and np.min(np.abs(blocked-sec(r["time"])))>4]
        self.rows={r["time"]:r for r in self.data_all}
        assert len(self.rows)==len(self.data_all) and not self.rows.keys() & (original|block)
    def get_gt_preprocessed(self, stamp):
        row=self.rows[stamp]
        path=Path(self.data_path)/row["path"].split("/")[-1]/"pcd"/(stamp+".pcd")
        return elevation(self,row,path)

def main(root):
    ds=Extra(root)
    out=Path("cache/extra");out.mkdir(parents=True,exist_ok=True)
    keys=["images","indices","gt","mask"]
    src=[np.load(Path("cache")/(k+".npy"),mmap_mode="r") for k in keys]
    arrays=[np.lib.format.open_memmap(out/(k+".npy"),mode="w+",dtype=v.dtype,shape=(len(ds),*v.shape[1:])) for k,v in zip(keys,src)]
    names=[]
    for i in range(len(ds)):
        left,right,gt,mask,lp,rp,name=ds[i]
        off=[]
        for u,v in (lp,rp):
            good=(u>=0)&(u<480)&(v>=0)&(v<264)
            mask=mask & good.reshape(164,64,40).all(2)
            off.append(v.clamp(0,263)*480+u.clamp(0,479))
        arrays[0][i]=((torch.stack((left,right))+1)*127.5).round().byte().numpy()
        arrays[1][i]=torch.stack(off).numpy()
        arrays[2][i]=gt.numpy()
        arrays[3][i]=(mask & (gt.abs()<20)).numpy()
        names.append(name)
        if (i+1)%100==0: print("Prepared extra",i+1,flush=True)
    for arr in arrays: arr.flush()
    np.save(out/"frames.npy",np.asarray(names))
    print("Extra training frames",len(names))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    torch.set_num_threads(2)
    main(p.parse_args().data)
