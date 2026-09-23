import torch
import torch.nn as nn
import torch.nn.functional as F

class APCC(nn.Module):
    def __init__(self, indim=192, bins=33):
        super().__init__()
        self.c2f_dim = bins
        self.conv_dim = indim

        # 1. 离散退化空间 [-1, 1]
        base_range = torch.arange(-1., 1. + 0.01, step=0.0625).reshape(1, -1)  
        self.base_range = nn.Parameter(base_range[None, :, :, None, None], requires_grad=False)  
        
        # 2. 主干：退化概率分布建模
        self.coarse_conv = nn.Sequential(   #MLP
            nn.Conv2d(indim, indim, kernel_size=1, stride=1, padding=0),
            nn.Hardswish(inplace=True),
            nn.Conv2d(indim, indim * bins, kernel_size=1, stride=1, padding=0)  # 针对 RGB
        ) 
        self.adapt_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(indim, indim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(indim // 4, indim*2, 1),  # [shift, scal]
            nn.Tanh()
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(indim, indim, 1, 1, 0, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
        )
    def forward(self, x):
        b, c, h, w = x.shape  
        
        params = self.adapt_head(x)  
        shift = params[:, :c].view(b, c, 1, 1, 1)       
#         模型在学习“退化强度”时，不仅能缩小（scale < 1），还能适度放大（scale > 1）。
        scale = (torch.sigmoid(params[:, c:]) * 2.0).view(b, c, 1, 1, 1)  
    
        # === 2. 分布估计 ===
        cost_feature = self.coarse_conv(x).view(b, c, self.c2f_dim, h, w)   
        prob = F.softmax(cost_feature, dim=2)  
        
        # === 3. 动态构建每个通道的 color_range ===
        base_range = self.base_range.to(x.device).view(1,1, self.c2f_dim, 1, 1)  
        color_range = shift + base_range * scale    
        
        # === 4. 恢复每通道逆退化特征 ===
        exp = torch.sum(prob * color_range, dim=2)  
        
        return x + self.fuse(exp)