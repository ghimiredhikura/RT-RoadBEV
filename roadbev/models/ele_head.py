import torch.nn as nn
import torch.nn.functional as F
from .submodule import *
from .efficientnet import efficientnet_cla

class EleCla2D(nn.Module):
    def __init__(self, feat_channel, num_grids, num_classes):
        super(EleCla2D, self).__init__()
        self.num_grids_x, self.num_grids_y, self.num_grids_z = num_grids
        self.feat_channel = feat_channel
        self.channel_reshaped = self.feat_channel * self.num_grids_y
        self.num_classes = num_classes

        self.inplanes = int(self.channel_reshaped/8)
        self.first_conv = nn.Sequential(
                        convbn(self.channel_reshaped, self.inplanes, 5, 1, 2, 1),
                        nn.ReLU(inplace=True))

        self.effnet_reg = efficientnet_cla(self.inplanes, self.num_classes)

        self.final_conv = nn.Sequential(convbn(self.num_classes, self.num_classes, 3, 1, 1, 1),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(self.num_classes, self.num_classes, kernel_size=1, stride=1,
                                                  padding=0, bias=False))

    def forward(self, feat_voxel):
        # feat_voxel: [B, C, Z, X, Y]
        B = feat_voxel.shape[0]
        #### get the BEV feature.  shape: [B, C_, num_grids_z, num_grids_x]
        feat_bev = feat_voxel.permute(0, 4, 1, 2, 3).reshape(B, self.channel_reshaped, self.num_grids_z, self.num_grids_x)  # [B,Y*C,Z,X]
        feat_bev = self.first_conv(feat_bev)
        feat_bev = self.effnet_reg(feat_bev)
        ele_cla_prob = self.final_conv(feat_bev)  # [B, num_classes, Z, X]

        return ele_cla_prob

class hourglass(nn.Module):
    def __init__(self, in_channels):
        super(hourglass, self).__init__()

        self.conv1 = nn.Sequential(convbn_3d(in_channels, in_channels * 2, 3, 2, 1), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(convbn_3d(in_channels * 2, in_channels * 2, 3, 1, 1), nn.ReLU(inplace=True))
        self.attention_block = attention_block(channels_3d=in_channels * 2, num_heads=16, block=(2,2,2))

        self.conv6 = nn.Sequential(
            nn.ConvTranspose3d(in_channels * 2, in_channels, 3, padding=1, output_padding=1, stride=2, bias=False),
            nn.BatchNorm3d(in_channels))

        self.redir1 = convbn_3d(in_channels, in_channels, kernel_size=1, stride=1, pad=0)

    def forward(self, x):
        conv1 = self.conv1(x)  # 1/2
        conv2 = self.conv2(conv1)  # 1/2
        conv3 = self.attention_block(conv2)

        conv6 = F.relu(self.conv6(conv3) + self.redir1(x), inplace=True)
        return conv6

class EleCla3D(nn.Module):
    def __init__(self, feat_channel, num_grids, num_classes):
        super(EleCla3D, self).__init__()
        self.feat_channel = feat_channel
        self.num_grids_x, self.num_grids_y, self.num_grids_z = num_grids
        self.num_classes = num_classes

        self.layer1 = nn.Sequential(
            convbn_3d(self.feat_channel, self.feat_channel, kernel_size=(3, 5, 5), stride=1, pad=(1, 2, 2)),  # 32
            nn.ReLU(inplace=True),
            hourglass(self.feat_channel),
            convbn_3d(self.feat_channel, self.feat_channel, kernel_size=(3, 5, 5), stride=1, pad=(1, 2, 2)),
            nn.ReLU(inplace=True),
            convbn_3d(self.feat_channel, int(self.feat_channel / 2), 3, 1, 1),
            nn.ReLU(inplace=True),
            hourglass(int(self.feat_channel / 2)),
            convbn_3d(int(self.feat_channel / 2), int(self.feat_channel / 2), 3, 1, 1),
            nn.ReLU(inplace=True),
            hourglass(int(self.feat_channel / 2)),
            convbn_3d(int(self.feat_channel / 2), int(self.feat_channel / 2), 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(int(self.feat_channel / 2), 1, kernel_size=3, padding=1, stride=1, bias=False)
            )

    def forward(self, feat_voxel):
        # feat_voxel: [B, C, Y, Z, X]
        prob_volume = self.layer1(feat_voxel) # [B, 1, Y, Z, X], without softmax
        prob_volume = F.interpolate(prob_volume, [self.num_classes, prob_volume.size()[3], prob_volume.size()[4]], mode='trilinear',
                              align_corners=True)
        prob_volume = prob_volume.squeeze(1)

        return prob_volume

class Hourglass_keti(nn.Module):
    def __init__(self, in_channels):
        super(Hourglass_keti, self).__init__()

        # Efficient downsampling
        self.conv1 = nn.Sequential(convbn_3d(in_channels, in_channels * 2, 3, 2, 1), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(convbn_3d(in_channels * 2, in_channels * 2, 3, 1, 1), nn.ReLU(inplace=True))

        # Adaptive attention heads for efficiency
        num_heads = min(16, in_channels // 4)
        self.attention_block = attention_block(channels_3d=in_channels * 2, num_heads=num_heads, block=(2,2,2))

        # Efficient upsampling: interpolate + conv instead of ConvTranspose3d
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True),
            convbn_3d(in_channels * 2, in_channels, 3, 1, 1)
        )

        # More efficient redirection path
        self.redir1 = convbn_3d(in_channels, in_channels, 1, 1, 0)

    def forward(self, x):
        dtype = x.dtype  # Preserve input dtype (important for FP16)

        # Use FP16 only during inference (when model is in eval mode)
        #if not self.training:  # Equivalent to model.eval()
        #x = x.half() if dtype != torch.float16 else x  # Convert to FP16 if not already

        conv1 = self.conv1(x)  # 1/2
        conv2 = self.conv2(conv1)  # 1/2
        conv3 = self.attention_block(conv2)  # Attention processing

        # Efficient upsampling
        upsampled = self.upsample(conv3)

        # Residual connection with redirection
        conv6 = F.relu(upsampled + self.redir1(x), inplace=True)

        # Convert back to original dtype for further processing
        #return conv6.to(dtype)  # Convert back to original dtype (FP32 or FP16)
        return conv6

class EleCla3DKeti(nn.Module):
    def __init__(self, feat_channel, num_grids, num_classes):
        super(EleCla3DKeti, self).__init__()
        self.feat_channel = feat_channel  # Reduce feature channels initially
        self.num_classes = num_classes

        self.layer1 = nn.Sequential(
            convbn_3d(self.feat_channel, self.feat_channel, (3, 3, 3), 1, (1, 1, 1)),
            nn.ReLU(inplace=True),
            Hourglass_keti(self.feat_channel),  # First hourglass block
            convbn_3d(self.feat_channel, self.feat_channel // 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            Hourglass_keti(self.feat_channel // 2),  # Second hourglass block
            convbn_3d(self.feat_channel // 2, self.feat_channel // 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(self.feat_channel // 2, 1, kernel_size=3, padding=1, stride=1, bias=False)
        )

    def forward(self, feat_voxel):
        prob_volume = self.layer1(feat_voxel)
        #prob_volume = F.interpolate(prob_volume, [self.num_classes, prob_volume.size(3), prob_volume.size(4)], mode='nearest')
        #prob_volume = prob_volume.squeeze(1)
        #print(prob_volume.shape)
        #return prob_volume

        # Convert to FP16 for faster computations
        if not self.training:
           prob_volume = prob_volume.half()

        # Step 1: Fast downsampling using nearest-neighbor interpolation
        size_3, size_4 = prob_volume.size(3), prob_volume.size(4)
        prob_volume = F.interpolate(prob_volume, scale_factor=0.5, mode='nearest')

        # Step 2: Smooth upsampling using trilinear interpolation
        prob_volume = F.interpolate(prob_volume,
                                    [self.num_classes, size_3, size_4],
                                    mode='trilinear', align_corners=True)

        # Convert back to FP32 if needed for further processing
        if not self.training:
            prob_volume = prob_volume.float()

        prob_volume = prob_volume.squeeze(1)
        #print(prob_volume.shape)
        return prob_volume
