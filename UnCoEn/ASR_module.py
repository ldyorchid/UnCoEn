import torch
import torch.nn as nn
import torch.nn.functional as F

class SRUpp(nn.Module):
    """Soft-gated SRU"""
    def __init__(self, channels, group_num=16):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=group_num, num_channels=channels)
        self.gate_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x_norm = self.norm(x)
        gate = self.gate_fc(x_norm)
        x_1 = x * gate
        x_2 = x * (1 - gate.detach())
        x_11, x_12 = torch.split(x_1, x_1.size(1) // 2, dim=1)  
        x_21, x_22 = torch.split(x_2, x_2.size(1) // 2, dim=1)  
        return torch.cat([x_11 + x_22, x_12 + x_21], dim=1)+x





class ASR(nn.Module):
    def __init__(self, channels, angRes, group_num=16, alpha=0.5):
        super().__init__()
        out_channels=channels//2
        self.SpaConv = nn.Sequential(
            nn.Conv2d(channels, out_channels, kernel_size=3, stride=1, dilation=int(angRes), padding=int(angRes), bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, dilation=int(angRes), padding=int(angRes), bias=False),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.AngConv = nn.Sequential(
            nn.Conv2d(channels, out_channels, kernel_size=angRes, stride=angRes, padding=0, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, angRes * angRes * out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.PixelShuffle(angRes),
        )
        self.sru = SRUpp(out_channels*2, group_num=group_num)
        self.fuse = nn.Conv2d(out_channels*2, out_channels*2, kernel_size=1, bias=False)  

    def forward(self, x):
        ang = self.AngConv(x)      
        spa = self.SpaConv(x)      
        fused = torch.cat([ang, spa], dim=1)
        fused = self.fuse(fused) 
        out = self.sru(fused) 
        return out+x
