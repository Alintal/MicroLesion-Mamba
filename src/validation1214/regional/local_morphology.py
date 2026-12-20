"""空间 Mamba 引导的病灶区域预测，以及由形态、局部回声产生的辅助分类证据。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.mamba_block import dynamic_depthwise_conv2d


def image_fields(image):
    """输入按工程既有方式补零。恢复有效矩形，并与 1/4 尺度灰度对齐。"""
    # 正式输入是标准化灰度的三通道副本。取首通道，按行列的非零支撑恢复有效矩形，平均池化后得到 I 与视野覆盖率。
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
        # fine、u、context 分别来自冻结主干的 U₂、U₃、G₃；对 G₃ 每个位置的特征向量归一化。
        g = F.layer_norm(context,(context.shape[-1],))
        # 沿位置取均值后生成四个非负且和为一的图像级权重。等权对照在下一步把系数固定为 1/4。
        alpha = self.router(g.mean(1)).softmax(-1)
        if not self.dynamic:
            alpha = torch.full_like(alpha,1/alpha.shape[1])
        # U₂ 还原为二维网格，经卷积块变为细尺度特征 A，尺寸为 24×32×32。
        high = self.fine(grid(fine))
        # A′ = A + DWConv(A, K)。加法两端坐标、通道相同；增强后的 A′ 随后与粗尺度路径拼接。
        high = high + dynamic_depthwise_conv2d(high,self.bank,alpha)
        # 在 16×16 网格上拼接 U₃ 和归一化的 G₃；压至 24 通道，再插值到 A′ 所在的 32×32 网格。
        low = self.coarse(grid(torch.cat((u,g),dim=-1)))
        low = F.interpolate(low,size=high.shape[-2:],mode="bilinear",align_corners=False)
        # A′ 与对齐后的粗特征沿通道拼接，合计 48 通道；两级融合卷积得到 16 通道。
        fused = self.merge(torch.cat((high,low),1))
        fused = F.interpolate(fused,size=gray.shape[-2:],mode="bilinear",align_corners=False)
        # 上采样到灰度网格后拼入 I，17→12→1 输出定位 logit 图 S；调用方逐点取 Sigmoid 得 Q。
        return self.map(torch.cat((fused,gray),1))

    @staticmethod
    def describe(probability,gray,valid):
        """固定阈值和描述符，无真实掩膜推理依赖；所有长度在影像平面计算。"""
        return LocalMorphology.from_mask(LocalMorphology.binary_mask(probability,valid),gray,valid)

    @staticmethod
    def binary_mask(probability,valid):
        """正式版的平滑、阈值、视野裁切、空掩膜回退。后续扰动只作用于此输出。"""
        prob = F.avg_pool2d(probability.float(),3,stride=1,padding=1)
        valid = (valid > 0.5).float()
        # 平滑 Q 后按 0.5 阈值取前景，并限制在有效视野 V 内。若前景为空，优先保留有效视野内峰值。
        mask = (prob >= 0.5).float()*valid
        peak = (prob*valid).flatten(2).argmax(-1,keepdim=True)
        fallback = torch.zeros_like(mask).flatten(2).scatter_(2,peak,1).reshape_as(mask)*valid
        mask = torch.where(mask.sum((2,3),keepdim=True)>0, mask, fallback)
        return mask

    @staticmethod
    def from_mask(mask,gray,valid):
        """已经二值化的轮廓直接测量，不做第二次平滑。"""
        valid = (valid > 0.5).float()
        def area(x):
            return x.sum((1,2,3))
        def mean(x,support):
            return area(x*support)/area(support).clamp_min(1)
        def extent(support,axis):
            present = support.amax(dim=axis).squeeze(1)>0
            idx = torch.arange(present.size(1),device=gray.device)[None,:]
            return ((idx*present).amax(1) - torch.where(present,idx,present.size(1)).amin(1)+1).clamp_min(1)
        # 四个外接跨度分别量化病灶 M 与视野 V 的宽、高；用它们计算相对尺寸、纵横比与矩形填充率。
        w,h = extent(mask,2),extent(mask,3)
        width,height = extent(valid,2),extent(valid,3)
        n = area(mask).clamp_min(1)
        x = torch.arange(gray.size(-1),device=gray.device)[None,None,None,:].float()
        y = torch.arange(gray.size(-2),device=gray.device)[None,None,:,None].float()
        dx = x - mean(x,mask)[:,None,None,None]
        dy = y - mean(y,mask)[:,None,None,None]
        xx,yy,xy = mean(dx.square(),mask),mean(dy.square(),mask),mean(dx*dy,mask)
        # 病灶像素坐标的二阶中心矩给出伸长程度与方向偏好；axis_ratio 对应归一化特征值差。
        anisotropy = ((xx-yy).square()+4*xy.square()).sqrt()/(xx+yy+1)
        padded = F.pad(mask,(1,1,1,1))
        # 水平、竖直相邻网格的二值跃变数之和近似周长；以面积平方根归一化。
        perimeter = area(padded.diff(dim=-1).abs())+area(padded.diff(dim=-2).abs())
        # 外环由 7×7 膨胀得到；5×5 腐蚀给出核心。病灶减去核心为边缘带，供同图灰度差与梯度测量。
        ring = (F.max_pool2d(mask,7,1,3)-mask)*valid
        core = (1-F.max_pool2d(1-mask,5,1,2))*mask
        rim = (mask-core).clamp_min(0)
        # 下方五行内的非病灶区，与病灶周围作同图对照。
        posterior = (F.max_pool2d(F.pad(mask,(0,0,5,0)),(6,1),stride=1)-mask)*valid
        inner,outer = mean(gray,mask),mean(gray,ring)
        gx = F.pad(gray.diff(dim=-1),(0,1)); gy = F.pad(gray.diff(dim=-2),(0,0,0,1))
        # 第 1–8 列为形态，第 9–14 列为内部灰度、离散度、内外差、缘核差、后方差和边缘梯度。顺序须与 names 及回归系数一致。
        return torch.stack((n/area(valid).clamp_min(1), w/width, h/height, h/w, n/(w*h),
                perimeter/n.sqrt(), anisotropy, (yy-xx)/(yy+xx+1),inner,
                (mean(gray.square(),mask)-inner.square()).clamp_min(0).sqrt(),
                inner-outer, mean(gray,rim)-mean(gray,core), mean(gray,posterior)-outer,
                mean((gx.square()+gy.square()).sqrt(),rim)),dim=1)

    def score(self,features):
        # 只使用训练时保存的均值和尺度。每项标准化测量乘对应系数即其对局部 logit 的带符号贡献，再加截距。
        scaled = (features-self.feature_mean)/self.feature_scale.clamp_min(1e-6)
        return (scaled*self.coefficient).sum(1,keepdim=True)+self.intercept
