"""Memory-mapped stereo pairs and teacher posteriors from the training partition."""
from pathlib import Path
import numpy as np
import torch
from roadbev.network import build_student, optimize_layout

CACHE = Path("cache")

class Samples:
    def __init__(self):
        if not (CACHE/"ready").exists():
            raise FileNotFoundError("Run python -m training.prepare first")
        self.data = {k: np.load(CACHE/(k + ".npy"), mmap_mode="r") for k in ("images", "indices", "gt", "mask")}
        with np.load(CACHE/"split.npz") as s:
            self.train, self.val = s["train"], s["val"]

    def get(self, index):
        def gpu(key):
            return torch.from_numpy(self.data[key][index].copy()).cuda().unsqueeze(0)
        return gpu("images").float().div_(127.5).sub_(1), gpu("indices"), gpu("gt"), gpu("mask")

@torch.inference_mode()
def cache_teacher():
    samples = Samples()
    model = optimize_layout(build_student(288, 1)).eval()
    dest = CACHE/"teacher-logits.npy"
    temp = CACHE/"teacher-logits.partial.npy"
    # Only training frames receive soft labels. Use row order from the split.
    data = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=(len(samples.train),80,164,64))
    with torch.autocast("cuda", dtype=torch.float16):
        for j, i in enumerate(samples.train):
            frames, indices, _, _ = samples.get(i)
            _, logits = model(frames, indices)
            if not logits.isfinite().all():
                raise ValueError(f"Invalid teacher output at {i}")
            data[j] = logits[0].half().cpu().numpy()
            if (j+1)%200 == 0:
                print(f"Teacher posteriors {j+1}/{len(data)}", flush=True)
    data.flush()
    del data
    temp.replace(dest)
    print(dest, flush=True)

if __name__ == "__main__":
    torch.set_num_threads(2)
    cache_teacher()
