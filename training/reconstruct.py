"""Layerwise least-squares recovery of a physically pruned network on training images."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from roadbev.network import build_student, optimize_layout
from training.train import validate
from training.training_data import Samples

def neighborhoods(x, positions, kernel):
    b,c,h,w = x.shape
    z = x.permute(0,2,3,1)
    y,j = positions//w,positions%w
    radius=kernel//2
    chunks=[]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            yy,xx=y+dy,j+dx
            good=(yy>=0)&(yy<h)&(xx>=0)&(xx<w)
            chunks.append(z[:,yy.clamp(0,h-1),xx.clamp(0,w-1)]*good[None,:,None])
    return torch.stack(chunks,-1).reshape(-1,c*kernel*kernel).float()

class Fit:
    def __init__(self, teacher_unit,student_unit, block):
        self.block = block
        self.student_unit = student_unit
        self.conv,self.bn = student_unit.block[-1] if block else student_unit
        self.features = self.teacher = self.student = None
        self.handles=[
            self.conv.register_forward_pre_hook(self.input_hook),
            teacher_unit.register_forward_hook(self.teacher_hook),
            student_unit.register_forward_hook(self.student_hook)]
        self.xx = self.xy = None
    def input_hook(self,module,inputs):
        self.features=inputs[0]
    def teacher_hook(self,module,inputs,output):
        self.teacher=output
    def student_hook(self,module,inputs,output):
        self.student=output
    def collect(self):
        b,c,h,w=self.student.shape
        positions=torch.randint(h*w,(min(384,h*w),),device="cuda")
        a=neighborhoods(self.features,positions,self.conv.kernel_size[0])
        a=torch.cat((a,torch.ones_like(a[:,:1])),1)
        y=(self.teacher-self.student).flatten(2)[:,:,positions].transpose(1,2).reshape(-1,c).float()
        if self.xx is None:
            self.xx=a.T@a
            self.xy=a.T@y
        else:
            self.xx.addmm_(a.T,a)
            self.xy.addmm_(a.T,y)
        self.features=self.student=self.teacher=None
    def apply(self):
        xx,xy=self.xx.double(),self.xy.double()
        ridge=xx.diagonal().mean()*0.02
        xx.diagonal().add_(ridge)
        delta=torch.linalg.solve(xx,xy).float()
        gain=self.bn.weight/(self.bn.running_var+self.bn.eps).sqrt()
        keep=gain.abs()>1e-5
        update=delta[:-1].T.reshape_as(self.conv.weight)
        change=update[keep]/gain[keep,None,None,None]
        budget=self.conv.weight[keep].flatten(1).norm(dim=1)*0.5
        scale=(budget/change.flatten(1).norm(dim=1).clamp_min(1e-8)).clamp(max=1)
        self.conv.weight[keep]+=change*scale[:,None,None,None]
        self.bn.bias.add_(delta[-1].clamp(-0.25,0.25))
        for h in self.handles:h.remove()

@torch.no_grad()
def main(a):
    torch.manual_seed(47)
    rng=np.random.default_rng(47)
    data=Samples()
    teacher=optimize_layout(build_student(288,1)).eval()
    model=optimize_layout(build_student(a.width,a.ratio)).eval()
    original=teacher.feature_extraction
    student=model.feature_extraction
    a.out.mkdir(parents=True,exist_ok=False)
    groups=[]
    # Calibrate each block after its upstream residual path has been corrected.
    for stage in ["l2","l3","l4"]:
        for left,right in zip(getattr(original,stage),getattr(student,stage)):
            groups.append((left,right,True))
    groups.append((original.final_conv[2],student.final_conv[2],False))
    ids=rng.choice(data.train, size=a.frames, replace=False)
    for n,(target,unit,block) in enumerate(groups):
        fit=Fit(target,unit,block)
        for i in ids:
            im=torch.from_numpy(data.data["images"][i].copy()).cuda().float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda",dtype=torch.float16):
                original(im)
                student(im)
            fit.collect()
        fit.apply()
        print(f"Layer {n+1}/{len(groups)}",flush=True)
    values=validate(model,data)
    print("Layerwise validation",values,flush=True)
    torch.save(dict(state=model.state_dict(),width=a.width,ratio=a.ratio,step=0),a.out/"best.pt")
    (a.out/"validation.json").write_text(json.dumps(dict(frames=len(ids),mae_cm=values[0],rmse_cm=values[1],bad_0_5_pct=values[2]),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--width",type=int,default=80)
    p.add_argument("--ratio",type=float,default=0.42)
    p.add_argument("--frames",type=int,default=24)
    torch.set_num_threads(2)
    main(p.parse_args())
