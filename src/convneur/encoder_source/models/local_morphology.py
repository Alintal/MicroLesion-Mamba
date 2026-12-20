"""空间 Mamba 引导的病灶区域预测，以及由形态、局部回声产生的辅助分类证据。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .mamba_block import dynamic_depthwise_conv2d


def image_fields(image):
    """输入按工程既有方式补零。恢复有效矩形，并与 1/4 尺度灰度对齐。"""
    gray = image[:, :1]
    nz = gray != 0
    valid = nz.any(-1, keepdim=True) & nz.any(-2, keepdim=True)
    return F.avg_pool2d(gray,4), F.avg_pool2d(valid.float(),4)


def grid(tokens):
    b,n,c = tokens.shape
    size = math.isqrt(n)
    if size*size != n:
        raise ValueError("Square spatial feature grid expected.")
    return tokens.transpose(1,2).reshape(b,c,size,size)


def conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs,outputs,3,padding=1,bias=False),
                         nn.GroupNorm(4,outputs),nn.GELU())


class LocalMorphology(nn.Module):
    """训练阶段以掩膜学习位置；分类阶段从预测区域计算与背景有参照的局部特征。"""
    names = ("area","relative_width","relative_height","height_width_ratio","bbox_fill",
             "perimeter_over_sqrt_area","axis_ratio","axis_alignment","gray_mean","gray_std",
             "inside_minus_ring","rim_minus_core","posterior_minus_ring","edge_strength")

    def __init__(self,fine_width,coarse_width,dynamic=True):
        super().__init__()
        self.dynamic = dynamic
        self.fine = conv_block(fine_width,24)
        self.coarse = conv_block(2*coarse_width,24)
        self.router = nn.Sequential(nn.Linear(coarse_width,16),nn.GELU(),nn.Linear(16,4))
        self.bank = nn.Parameter(torch.empty(4,24,1,3,3))
        nn.init.uniform_(self.bank,-1/3,1/3)
        self.merge = nn.Sequential(conv_block(48,24),conv_block(24,16))
        self.map = nn.Sequential(conv_block(17,12),nn.Conv2d(12,1,1))
        self.register_buffer("feature_mean",torch.zeros(len(self.names)))
        self.register_buffer("feature_scale",torch.ones(len(self.names)))
        self.register_buffer("coefficient",torch.zeros(len(self.names)))
        self.register_buffer("intercept",torch.zeros(()))

    def locate(self,fine,u,context,gray):
        g = F.layer_norm(context,(context.shape[-1],))
        alpha = self.router(g.mean(1)).softmax(-1)
        if not self.dynamic:
            alpha = torch.full_like(alpha,1/alpha.shape[1])
        high = self.fine(grid(fine))
        high = high + dynamic_depthwise_conv2d(high,self.bank,alpha)
        low = self.coarse(grid(torch.cat((u,g),dim=-1)))
        low = F.interpolate(low,size=high.shape[-2:],mode="bilinear",align_corners=False)
        fused = self.merge(torch.cat((high,low),1))
        fused = F.interpolate(fused,size=gray.shape[-2:],mode="bilinear",align_corners=False)
        return self.map(torch.cat((fused,gray),1))

    @staticmethod
    def describe(probability,gray,valid):
        """固定阈值和描述符，无真实掩膜推理依赖；所有长度在影像平面计算。"""
        prob = F.avg_pool2d(probability.float(),3,stride=1,padding=1)
        valid = (valid > 0.5).float()
        mask = (prob >= 0.5).float()*valid
        peak = (prob*valid).flatten(2).argmax(-1,keepdim=True)
        fallback = torch.zeros_like(mask).flatten(2).scatter_(2,peak,1).reshape_as(mask)*valid
        mask = torch.where(mask.sum((2,3),keepdim=True)>0, mask, fallback)

        return LocalMorphology.describe_mask(mask,gray,valid)

    @staticmethod
    def describe_mask(mask,gray,valid):
        def area(x):
            return x.sum((1,2,3))
        def mean(x,support):
            return area(x*support)/area(support).clamp_min(1)
        def extent(support,axis):
            present = support.amax(dim=axis).squeeze(1)>0
            idx = torch.arange(present.size(1),device=gray.device)[None,:]
            return ((idx*present).amax(1) - torch.where(present,idx,present.size(1)).amin(1)+1).clamp_min(1)
        w,h = extent(mask,2),extent(mask,3)
        width,height = extent(valid,2),extent(valid,3)
        n = area(mask).clamp_min(1)
        x = torch.arange(gray.size(-1),device=gray.device)[None,None,None,:].float()
        y = torch.arange(gray.size(-2),device=gray.device)[None,None,:,None].float()
        dx = x - mean(x,mask)[:,None,None,None]
        dy = y - mean(y,mask)[:,None,None,None]
        xx,yy,xy = mean(dx.square(),mask),mean(dy.square(),mask),mean(dx*dy,mask)
        anisotropy = ((xx-yy).square()+4*xy.square()).sqrt()/(xx+yy+1)
        padded = F.pad(mask,(1,1,1,1))
        perimeter = area(padded.diff(dim=-1).abs())+area(padded.diff(dim=-2).abs())
        ring = (F.max_pool2d(mask,7,1,3)-mask)*valid
        core = (1-F.max_pool2d(1-mask,5,1,2))*mask
        rim = (mask-core).clamp_min(0)
        # 下方五行内的非病灶区，与病灶周围作同图对照。
        posterior = (F.max_pool2d(F.pad(mask,(0,0,5,0)),(6,1),stride=1)-mask)*valid
        inner,outer = mean(gray,mask),mean(gray,ring)
        gx = F.pad(gray.diff(dim=-1),(0,1)); gy = F.pad(gray.diff(dim=-2),(0,0,0,1))
        return torch.stack((n/area(valid).clamp_min(1), w/width, h/height, h/w, n/(w*h),
                perimeter/n.sqrt(), anisotropy, (yy-xx)/(yy+xx+1),inner,
                (mean(gray.square(),mask)-inner.square()).clamp_min(0).sqrt(),
                inner-outer, mean(gray,rim)-mean(gray,core), mean(gray,posterior)-outer,
                mean((gx.square()+gy.square()).sqrt(),rim)),dim=1)

    def score(self,features):
        scaled = (features-self.feature_mean)/self.feature_scale.clamp_min(1e-6)
        return (scaled*self.coefficient).sum(1,keepdim=True)+self.intercept
