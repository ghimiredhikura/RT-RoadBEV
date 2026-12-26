"""Compact RT-RoadBEV. The archived model remains available for baseline evaluation."""
import torch
from torch import nn
from roadbev.models.model import Elevation
import torch.nn.functional as F

def dense_readout(scores):
    # The original decoder spans the even voxel centres (0..38, 0..162, 0..62).
    # Include the odd centres between them while preserving exactly those endpoints.
    return F.interpolate(scores[:,:,:-1,:-1,:-1], size=(80,164,64),
                         mode="trilinear", align_corners=True).squeeze(1).float()

def select_conv(conv, output=None, inputs=None):
    w = conv.weight.detach()
    if output is not None:
        w = w[output]
        if conv.bias is not None:
            conv.bias = nn.Parameter(conv.bias.detach()[output])
    if inputs is not None:
        w = w[:, inputs]
    if conv.groups > 1:
        conv.groups = w.shape[0]
    conv.in_channels = w.shape[1]*conv.groups
    conv.out_channels = w.shape[0]
    conv.weight = nn.Parameter(w.contiguous())

def select_bn(bn, keep):
    bn.num_features = len(keep)
    bn.weight = nn.Parameter(bn.weight.detach()[keep])
    bn.bias = nn.Parameter(bn.bias.detach()[keep])
    bn.running_mean = bn.running_mean[keep]
    bn.running_var = bn.running_var[keep]

def importance(conv, bn, following):
    # Rank each channel by its contribution to the next layer after BN folding.
    gain = bn.weight.detach().abs() / (bn.running_var + bn.eps).sqrt()
    incoming = conv.weight.detach().flatten(1).norm(dim=1)
    outgoing = following.weight.detach().transpose(0,1).flatten(1).norm(dim=1)
    return gain * incoming * outgoing

def indices(score, size):
    return score.topk(size).indices.sort().values

def prune_backbone(backbone, width, ratio, reference=None):
    """Physically remove channels from connected operations, including SE."""
    fusion = backbone.final_conv
    keep = indices(importance(*fusion[0], fusion[2][0]), width)
    select_conv(fusion[0][0], output=keep)
    select_bn(fusion[0][1], keep)
    select_conv(fusion[2][0], inputs=keep)
    for name in ("l2", "l3", "l4"):
        for i, unit in enumerate(getattr(backbone,name)):
            expand, depthwise, se, project = unit.block
            channels = expand[0].out_channels
            original = channels if reference is None else getattr(reference,name)[i].block[0][0].out_channels
            target = max(16, round(original * ratio / 16) * 16)
            if target >= channels:
                continue
            score = importance(depthwise[0], depthwise[1], project[0])
            score *= (expand[1].weight.detach().abs() / (expand[1].running_var + expand[1].eps).sqrt()).sqrt()
            keep = indices(score, target)
            select_conv(expand[0], output=keep)
            select_bn(expand[1], keep)
            select_conv(depthwise[0], output=keep)
            select_bn(depthwise[1], keep)
            select_conv(se.fc1, inputs=keep)
            select_conv(se.fc2, output=keep)
            select_conv(project[0], inputs=keep)

class Stereo(Elevation):
    def __init__(self, width=128, ratio=0.75):
        super().__init__(True,[64,40,164],0.2,0.5)
        self.width, self.ratio = width, ratio

    def single_view(self, images, indices):
        batch = images.shape[0]
        features = self.feature_extraction(images.flatten(0,1).contiguous(memory_format=torch.channels_last))
        if getattr(self,"subpixel",0):
            from roadbev.subpixel import sample_features
            voxels = sample_features(features,indices,self.subpixel)
        else:
            flat = features.flatten(2)
            idx = indices.flatten(0,1).long()
            voxels = flat.gather(2,idx[:,None,:].expand(-1,flat.shape[1],-1))
        voxels = voxels.reshape(batch,2,features.shape[1],164,64,40)
        product = (voxels[:,0]*voxels[:,1]).permute(0,1,4,2,3).contiguous(memory_format=torch.channels_last_3d)
        if getattr(self, "dense_readout", False):
            logits = dense_readout(self.ele_head.layer1(product))
        else:
            logits = self.ele_head(product).float()
        height = (logits.softmax(1)*self.ele_values).sum(1)
        return height, logits

    def forward(self,images,indices):
        return predict_views(self.single_view,images,indices,self)

def predict_views(forward,images,indices,model):
    count=getattr(model,"phases",1)
    if count==1:
        return forward(images,indices)
    from roadbev.view_shift import PHASES,translate
    heights=[]
    for dx,dy in PHASES[:count]:
        x,idx=translate(images,indices,dx,dy,getattr(model,"subpixel",0))
        height,logits=forward(x,idx)
        heights.append(height)
        if not dx and not dy:base_logits=logits
    return torch.stack(heights).mean(0),base_logits

def build_student(width, ratio, weights=None):
    if not 1 <= width <= 288 or not 0 < ratio <= 1:
        raise ValueError("Expected 1–288 fusion channels and a bottleneck retention in (0, 1]")
    model = Stereo(width,ratio)
    if weights is None:
        model.load_state_dict(torch.load("teacher.pt",map_location="cpu",weights_only=True))
    prune_backbone(model.feature_extraction,width,ratio)
    if weights is not None:
        model.load_state_dict(weights, strict=True)
    return model.cuda()

def optimize_layout(model):
    model.feature_extraction.to(memory_format=torch.channels_last)
    for layer in model.ele_head.modules():
        if isinstance(layer, nn.Conv3d):
            layer.to(memory_format=torch.channels_last_3d)
    return model

def load_student(file):
    saved = torch.load(file,map_location="cpu",weights_only=True)
    model = optimize_layout(build_student(saved["width"],saved["ratio"],saved["state"]))
    model.dense_readout = saved.get("dense_readout", False)
    model.subpixel = saved.get("subpixel",0)
    model.phases = saved.get("phases",1)
    if model.phases not in (1,2,4):raise ValueError("Unknown stereo phase count")
    if "height_centers" in saved:
        model.ele_values.copy_(saved["height_centers"].reshape_as(model.ele_values))
    return model
