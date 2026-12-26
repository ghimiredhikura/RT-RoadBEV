"""Cache the training split only. Keep test data out of model selection."""
from pathlib import Path
import argparse
import numpy as np
import torch
from roadbev.dataset import RSRD

def split(ds):
    # Both validation recording folders are excluded from student updates.
    validation = []
    training = []
    for i, row in enumerate(ds.data_all):
        sequence = row["path"].split("/")[-1]
        held_out = sequence in ("2023-04-08-03-15-19", "2023-04-09-02-20-51")
        (validation if held_out else training).append(i)
    assert len(validation) == 122 and len(training) == 1088
    return training, validation

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    args = parser.parse_args()
    ds = RSRD(True,True,2,args.data)
    test = RSRD(False,True,2,args.data)
    names = [row["time"] for row in ds.data_all]
    assert len(names)==len(set(names))==1210
    assert not set(names).intersection(row["time"] for row in test.data_all)
    out=Path("cache")
    out.mkdir(exist_ok=True)
    train, val = split(ds)
    np.savez(out/"split.npz", train=train, val=val, frames=names)
    data = {
        "images":np.lib.format.open_memmap(out/"images.npy",mode="w+",dtype=np.uint8,shape=(len(ds),2,3,528,960)),
        "indices":np.lib.format.open_memmap(out/"indices.npy",mode="w+",dtype=np.int32,shape=(len(ds),2,164*64*40)),
        "gt":np.lib.format.open_memmap(out/"gt.npy",mode="w+",dtype=np.float32,shape=(len(ds),164,64)),
        "mask":np.lib.format.open_memmap(out/"mask.npy",mode="w+",dtype=bool,shape=(len(ds),164,64))
    }
    for i in range(len(ds)):
        left,right,gt,mask,lp,rp,time=ds[i]
        assert time==names[i]
        data["images"][i]=((torch.stack([left,right])+1)*127.5).round().byte().numpy()
        for j,p in enumerate([lp,rp]):
            assert (p>=0).all() and p[0].max()<480 and p[1].max()<264
            data["indices"][i,j]=(p[1]*480+p[0]).numpy()
        data["gt"][i]=gt.numpy()
        data["mask"][i]=(mask.bool() & (gt.abs()<20)).numpy()
        if (i+1)%100==0: print(i+1,flush=True)
    for a in data.values(): a.flush()
    (out/"ready").write_text("1210\n")
    print("Cached",len(ds),"training pairs")

if __name__=="__main__":
    torch.set_num_threads(2)
    main()
