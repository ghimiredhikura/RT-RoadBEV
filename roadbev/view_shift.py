"""Joint stereo image and voxel-address translation for phase averaging."""
import torch.nn.functional as F

# Feature-plane shifts, in pixels. Both cameras and their projections move together.
PHASES=((0,0),(2,2),(-2,-2),(2,-2))
def translate(images,idx,dx,dy,subpixel):
    if not dx and not dy:return images,idx
    h,w=images.shape[-2:]
    sx,sy=2*dx,2*dy
    images=F.pad(images.flatten(0,1),(max(sx,0),max(-sx,0),max(sy,0),max(-sy,0)),mode="replicate")
    images=images[:,:,max(-sy,0):max(-sy,0)+h,max(-sx,0):max(-sx,0)+w].unsqueeze(0)
    if subpixel:
        u=((idx & 16383)+dx*32).clamp(0,480*32-1)
        v=((idx >> 14)+dy*32).clamp(0,264*32-1)
        idx=u | (v << 14)
    else:
        idx=((idx//480+dy).clamp(0,263)*480+(idx%480+dx).clamp(0,479))
    return images,idx
