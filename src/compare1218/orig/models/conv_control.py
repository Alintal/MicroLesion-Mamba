"""消融 C1：用沿原扫描轴的普通因果卷积替代选择性递推。"""
import torch
from torch import nn
from torch.nn import functional as F


class LocalSequenceConv(nn.Module):
    """保留共同的输入投影、短卷积、内部门控和输出投影，仅替换状态空间部分。

    用卷积核宽度 3 的普通一维卷积和逐点卷积构成局部残差。沿序列
    只读本步及前两步，不写入隐状态。通道路径仍沿通道编号处理。
    隐宽取最接近被替换参数量的整数，未对齐推理时延或浮点运算量。
    """
    def __init__(self, old):
        super().__init__()
        self.in_proj, self.conv1d, self.out_proj = old.in_proj, old.conv1d, old.out_proj
        inner = old.d_inner
        budget = sum(p.numel() for name,p in old.named_parameters()
                     if name.startswith(("x_proj.", "dt_proj.")) or name in ("A_log", "D"))
        hidden = max(1, round(budget / (4 * inner)))
        self.reduce = nn.Conv1d(inner, hidden, 3, bias=False)
        self.expand = nn.Conv1d(hidden, inner, 1, bias=False)

    def forward(self, x):
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :x.shape[1]])
        # 左边补两个零保持因果与序列长度。直通项对应原模块内的跳接。
        delta = self.expand(F.silu(self.reduce(F.pad(u, (2, 0)))))
        return self.out_proj((u + delta).transpose(1, 2) * F.silu(z))
