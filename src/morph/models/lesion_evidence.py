"""由空间 Mamba 特征产生病灶位置和局部良恶性证据。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .mamba_block import dynamic_depthwise_conv2d


class LesionEvidence(nn.Module):
    """第三阶段的局部读出，接收相同位置的空间输入 U 和扫描结果 G。"""

    def __init__(self, width, mode, hidden=32, kernels=4):
        super().__init__()
        self.mode = mode
        self.project = nn.Sequential(nn.Conv2d(2 * width, hidden, 1), nn.GroupNorm(4, hidden), nn.GELU())
        self.locator = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                                     nn.GELU(), nn.Conv2d(hidden, 1, 1))
        self.router = nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, kernels))
        self.kernels = nn.Parameter(torch.empty(kernels, hidden, 1, 3, 3))
        nn.init.uniform_(self.kernels, -1/3, 1/3)
        self.readout = nn.Sequential(nn.LayerNorm(3*hidden+1), nn.Linear(3*hidden+1, 32),
                                     nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, u, context):
        batch, length, width = u.shape
        size = math.isqrt(length)
        if size*size != length or context.shape != u.shape:
            raise ValueError("Expected aligned square stage-3 spatial features.")
        context = F.layer_norm(context, (width,))
        tokens = torch.cat((u, context), dim=-1).transpose(1, 2).reshape(batch, 2*width, size, size)
        grid = self.project(tokens)
        position = self.locator(grid)
        alpha = self.router(context.mean(1)).softmax(-1)
        if self.mode == "static":
            alpha = torch.full_like(alpha, 1 / alpha.shape[1])
        feature = (grid + dynamic_depthwise_conv2d(grid, self.kernels, alpha)).flatten(2)
        # 辅助掩膜监督 q；推理时 q 完全由影像预测。对照保持同一个位置头。
        q = position.float().sigmoid().flatten(2)
        region = torch.ones_like(q) if self.mode == "uniform" else q
        weight = region / region.sum(-1, keepdim=True).clamp_min(1e-8)
        local_mean = (feature * weight).sum(-1)
        contrast = local_mean - feature.mean(-1)
        spread = ((feature-local_mean.unsqueeze(-1)).square() * weight).sum(-1).clamp_min(1e-6).sqrt()
        descriptor = torch.cat((local_mean, contrast, spread, q.mean(-1)), dim=-1)
        return self.readout(descriptor), position
