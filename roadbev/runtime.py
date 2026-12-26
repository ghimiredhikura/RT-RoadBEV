"""Inference-only folding and optional fused stereo projection on NVIDIA GPUs."""
import copy
from torch import nn
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval
import torch.nn.functional as F
from roadbev.network import optimize_layout, dense_readout, predict_views

KERNEL = r"""
#include <cuda_fp16.h>
extern "C" __global__ void stereo(const half* feat, const int* indices, half* out){
    const int offset = blockIdx.x * blockDim.x + threadIdx.x;
    const int cells = 164 * 64;
    const int volume = cells * 40;
    if(offset >= volume * 64) return;
    const int channel = offset % 64;
    const int v = offset / 64;
    const int index = (v % cells) * 40 + v / cells;
    const int left = indices[index];
    const int right = indices[index + volume];
    out[offset] = __hmul(feat[left * 64 + channel],
                         feat[(264 * 480 + right) * 64 + channel]);
}
"""

SUBPIXEL_KERNEL = r"""
#include <cuda_fp16.h>
__device__ float sample(const half* image, int a, int c, float blend) {
    const int ux=a & 16383, uy=a >> 14;
    const float x=fminf(479,fmaxf(0,(ux >> 5)+(((ux & 31)+0.5f)/32-0.5f)*blend));
    const float y=fminf(263,fmaxf(0,(uy >> 5)+(((uy & 31)+0.5f)/32-0.5f)*blend));
    const int i=(int)x, j=(int)y, i1=min(i+1,479), j1=min(j+1,263);
    const float dx=x-i, dy=y-j;
    const float a0=__half2float(image[(j*480+i)*64+c]), a1=__half2float(image[(j*480+i1)*64+c]);
    const float b0=__half2float(image[(j1*480+i)*64+c]), b1=__half2float(image[(j1*480+i1)*64+c]);
    const float lo=fmaf(dx,a1-a0,a0), hi=fmaf(dx,b1-b0,b0);
    return fmaf(dy,hi-lo,lo);
}
extern "C" __global__ void subpixel(const half* feat,const int* addr,half* out,float blend) {
    const int off=blockIdx.x*blockDim.x+threadIdx.x, cells=164*64, volume=cells*40;
    if(off>=volume*64) return;
    const int c=off%64, v=off/64, k=(v%cells)*40+v/cells;
    out[off]=__hmul(__float2half(sample(feat,addr[k],c,blend)),
                    __float2half(sample(feat+264*480*64,addr[k+volume],c,blend)));
}
"""

def projection(features, indices, subpixel=0):
    """B=1. Feature maps arrive in channels-last order. Stay on the torch stream."""
    import cupy as cp
    if not hasattr(projection,"kernel"):
        projection.kernel = cp.RawKernel(KERNEL, "stereo")
        projection.subpixel = cp.RawKernel(SUBPIXEL_KERNEL, "subpixel")
    device = features.device
    with cp.cuda.Device(device.index), cp.cuda.Stream.from_external(torch.cuda.current_stream(device)):
        features = features.contiguous(memory_format=torch.channels_last)
        indices = indices.int().contiguous()
        out = torch.empty((1,64,40,164,64),device=device,dtype=torch.float16,memory_format=torch.channels_last_3d)
        n = out.numel()
        args = tuple(cp.asarray(a.detach()) for a in (features,indices,out))
        if subpixel:
            projection.subpixel(((n+255)//256,), (256,), args + (cp.float32(subpixel),))
        else:
            projection.kernel(((n+255)//256,), (256,), args)
    return out

def fold(module):
    # Fuse only adjacent convolution / BatchNorm pairs in verified sequential paths.
    for child in module.children():
        fold(child)
    if isinstance(module,nn.Sequential):
        for i in range(len(module)-1):
            if isinstance(module[i], (nn.Conv2d,nn.Conv3d)) and isinstance(module[i+1], (nn.BatchNorm2d,nn.BatchNorm3d)):
                module[i] = fuse_conv_bn_eval(module[i], module[i+1])
                module[i+1] = nn.Identity()

class Deployment(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.model = copy.deepcopy(base).eval()
        fold(self.model)
        # The archived head keeps only even D/H/W coordinates after the last
        # convolution. Evaluate that convolution directly at those coordinates.
        if not getattr(self.model,"dense_readout",False):
            self.model.ele_head.layer1[-1].stride = (2,2,2)
        optimize_layout(self.model)

    def forward(self,images,indices):
        return predict_views(self.single_view,images,indices,self.model)

    def single_view(self, images, indices):
        features = self.model.feature_extraction(images.flatten(0,1).contiguous(memory_format=torch.channels_last))
        if features.shape != (2,64,264,480) or features.dtype != torch.float16:
            raise ValueError("Deployment expects a single stereo pair in CUDA FP16 autocast")
        volume = self.model.ele_head.layer1(projection(features,indices,getattr(self.model,"subpixel",0)))
        if getattr(self.model,"dense_readout",False):
            logits = dense_readout(volume)
        else:
            logits = F.interpolate(volume, size=(80,164,64), mode="trilinear",
                                   align_corners=True).squeeze(1).float()
        return (logits.softmax(1)*self.model.ele_values).sum(1), logits
