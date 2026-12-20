"""论文两项创新的核心模块，供完整分类器在 layer2、layer3 后调用。

外部接口：[B,D,H,W] -> [B,D,H,W]；内部统一使用行优先位置序列。
第一项创新：独立的空间/通道 Mamba 并行建模，用位置级 g 互补融合。
本批整图对照均关闭历史局部残差。论文第四章用独立解码器和十四项评分。
本文件不读图像、不计算分类损失；这些工作分别由 datasets.py 和 engine.py 完成。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .selective_ssm import MambaMixer


def dynamic_depthwise_conv2d(x: Tensor, kernels: Tensor, alpha: Tensor) -> Tensor:
    """将 alpha 加权的基础核用于逐样本二维深度卷积。

    x: [B,d,H,W]；kernels: [K,d,1,k,k]；alpha: [B,K]。
    输出与 x 同形。B*d 个分组同时隔离样本和通道，不将不同患者混合。
    effective 直接由张量运算产生，因此梯度同时到达核库、alpha 和输入 x。
    """
    batch, channels, height, width = x.shape
    if kernels.ndim != 5 or kernels.shape[1:3] != (channels, 1) or alpha.shape != (batch, kernels.shape[0]):
        raise ValueError("Dynamic kernel/channel/mixture dimensions do not match.")
    kernel_size = kernels.shape[-1]
    if kernel_size != kernels.shape[-2] or kernel_size % 2 != 1:
        raise ValueError("Dynamic kernels must be square and odd-sized.")
    # 只对核索引 K 求和：每幅影像得到一个 [d,1,k,k] 有效深度卷积核。
    # 每幅图共用一组核系数。先沿核库维加权，再把样本与通道并入卷积分组，各图像的有效核独立。
    effective = torch.einsum("bk,kcijl->bcijl", alpha.to(kernels.dtype), kernels).to(x.dtype)
    # 将批次并入分组维执行一次卷积，随后恢复 B；没有复制到冻结卷积层。
    result = F.conv2d(x.reshape(1, batch * channels, height, width),
                      effective.reshape(batch * channels, 1, kernel_size, kernel_size),
                      padding=kernel_size // 2, groups=batch * channels)
    return result.reshape(batch, channels, height, width)


class DynamicLocalEnhancement(nn.Module):
    """第四章：由全局上下文选择局部算子，再控制局部残差的加入强度。

    主模型使用 dynamic_gated。static/mean/dynamic 是局部增强消融配置；
    control_source=input 仅供控制来源消融，主模型使用 context，即空间 Mamba 的 G。
    """

    def __init__(self, width: int, mode: str = "dynamic_gated", kernels: int = 4,
                 control_source: str = "context"):
        """建立基础核库、核权重生成器及可选的局部门控；width 对应瓶颈宽度 d。"""
        super().__init__()
        if mode not in {"static", "mean", "dynamic", "dynamic_gated"}:
            raise ValueError(f"Unknown local mode {mode}")
        if kernels < 1 or control_source not in {"context", "input"}:
            raise ValueError("Invalid kernel count / control source.")
        self.mode, self.width, self.control_source = mode, width, control_source
        count = 1 if mode == "static" else kernels
        self.kernel_bank = nn.Parameter(torch.empty(count, width, 1, 3, 3))
        # 每个通道使用 3x3 邻域，初始化的 fan_in=9；基础核本身也是可训练参数。
        nn.init.uniform_(self.kernel_bank, -1 / math.sqrt(9), 1 / math.sqrt(9))
        if mode in {"dynamic", "dynamic_gated"}:
            # d -> q -> K：生成样本级组合分数，softmax 在 forward 中沿 K 归一化。
            q = max(4, width // 4)
            self.kernel_router = nn.Sequential(nn.Linear(width, q), nn.GELU(), nn.Linear(q, count))
        if mode == "dynamic_gated":
            # [G;L] 的最后一维为 2d，输出 d 个 beta，实现逐位置逐通道控制。
            self.local_gate = nn.Linear(2 * width, width, bias=True)
            nn.init.zeros_(self.local_gate.bias)

    def forward(self, u: Tensor, context: Tensor, height: int, width: int,
                return_aux: bool = False):
        """接收同坐标的 U、G[B,H*W,d]，返回 G+beta*L；诊断时另返回中间量。"""
        batch, length, channels = u.shape
        if context.shape != u.shape or height * width != length or channels != self.width:
            raise ValueError("Local enhancement requires aligned [B,H*W,d] inputs.")
        if self.mode in {"static", "mean"}:
            alpha = u.new_full((batch, self.kernel_bank.shape[0]), 1 / self.kernel_bank.shape[0])
        else:
            # 沿位置平均，不沿批次平均：整图控制描述仍然对每幅影像独立计算。
            source = context if self.control_source == "context" else u
            alpha = self.kernel_router(source.mean(dim=1)).softmax(dim=-1)
        # 先交换位置轴/通道轴，再恢复 H、W，避免直接 reshape 打乱空间对应。
        image = u.transpose(1, 2).reshape(batch, channels, height, width)
        local = dynamic_depthwise_conv2d(image, self.kernel_bank, alpha).flatten(2).transpose(1, 2)
        # beta[B,N,d] 调节局部残差；它不同于外层 g[B,N,1] 的分支比例。
        beta = torch.sigmoid(self.local_gate(torch.cat((context, local), dim=-1))) if (
            self.mode == "dynamic_gated") else torch.ones_like(local)
        enhanced = context + beta * local
        if return_aux:
            return enhanced, {"alpha": alpha, "beta": beta, "local": local, "context": context}
        return enhanced


class SpatialChannelMamba(nn.Module):
    """完整优化块：空间分支内部做局部增强，外部与通道分支融合并残差输出。

    输入/输出均为 [B,D,H,W]。N<->m 投影依赖固定的 H、W，换分辨率需重建网络。
    fusion 的 spatial/serial/fixed/gated 对应 A0/A1/A2/A3；
    local_mode 的 none/static/mean/dynamic/dynamic_gated 对应 B0/B1/B2/B3/B4。
    此处局部残差仅兼容早期检查点。本轮实验 local_mode 固定为 none。
    """

    def __init__(self, channels: int, height: int, width: int, fusion: str = "gated",
                 local_mode: str = "dynamic_gated", d_state: int = 16, expand: int = 2,
                 d_conv: int = 4, backend: str = "auto", chunk_size: int = 64,
                 kernels: int = 4, control_source: str = "context"):
        """按当前插入阶段的 D、H、W，独立建立两路 Mamba 及其投影和门控。"""
        super().__init__()
        if fusion not in {"spatial", "serial", "fixed", "gated", "shared", "aff"}:
            raise ValueError(f"Unknown fusion {fusion}")
        if min(channels, height, width) < 1:
            raise ValueError("Module dimensions must be positive.")
        self.channels, self.height, self.width = channels, height, width
        self.fusion = fusion
        if fusion == "aff":
            from .aff import AFF
            self.aff = AFF(channels,r=4)
        # N=H*W；d 压缩空间分支的通道，m 压缩通道分支的空间描述。
        n, d, m = height * width, max(2, channels // 3), max(2, height * width // 8)
        mixer = dict(d_state=d_state, expand=expand, d_conv=d_conv, backend=backend, chunk_size=chunk_size)
        # 空间序列长度是 N、表示宽度是 d；Ms 包含完整 Mamba 内部运算。
        self.spatial_down = nn.Linear(channels, d, bias=False)
        self.spatial_norm = nn.LayerNorm(d)
        self.spatial_mamba = MambaMixer(d, **mixer)
        self.spatial_up = nn.Linear(d, channels, bias=False)
        self.local = None if local_mode == "none" else DynamicLocalEnhancement(d, local_mode, kernels, control_source)
        if fusion != "spatial":
            # 轴交换后以 D 为序列长度，以 m 为表示宽度；Mc 与 Ms 参数完全独立。
            self.channel_down = nn.Linear(n, m, bias=False)
            self.channel_norm = nn.LayerNorm(m)
            self.channel_mamba = MambaMixer(m, **mixer)
            self.channel_up = nn.Linear(m, n, bias=False)
        if fusion in {"gated", "shared"}:
            # 每个位置输出一个标量，后续广播到该位置所有 D 个通道。
            self.branch_gate = nn.Sequential(nn.Linear(2 * channels, max(4, channels // 4)),
                                              nn.GELU(), nn.Linear(max(4, channels // 4), 1))
        self.output_projection = nn.Linear(channels, channels, bias=False)

    def forward(self, image: Tensor, return_aux: bool = False):
        """执行空间-通道协同 Mamba 模块的前向传播。

        将输入图像展平为 token 序列后，先经空间分支（降维 + Mamba）建模
        全局上下文，可选地叠加动态局部增强；再按融合策略与通道分支输出
        融合，最后经输出投影并与输入做残差连接。

        Args:
            image: 输入图像张量，形状须为 [B, channels, height, width]，
                空间尺寸须与构建模型时一致，否则抛出 ValueError。
            return_aux: 是否返回辅助诊断信息，默认为 False。

        Returns:
            return_aux 为 False 时，仅返回与输入同形状的输出张量
            [B, channels, height, width]；为 True 时返回 (result, aux)
            元组，aux 为字典，可能包含局部增强的 "alpha"、"beta"、
            "local"、"context" 以及融合权重 "g"（仅当对应模块启用时存在）。
        """
        if image.ndim != 4 or tuple(image.shape[1:]) != (self.channels, self.height, self.width):
            raise ValueError(f"Expected [B,{self.channels},{self.height},{self.width}], got {tuple(image.shape)}. "
                             "Changing resolution requires rebuilding and retraining the model.")
        # 1. 输入序列 X[B,N,D]。两路都来自同一个 X，主模型为并行关系。
        x = image.flatten(2).transpose(1, 2)
        # 2. U[B,N,d] -> Ms -> G[B,N,d]。
        u = self.spatial_norm(self.spatial_down(x))
        # 空间序列的相邻步对应行优先展开的位置。扫描前的 u 对应 U；扫描后的 context 对应 G。
        context = self.spatial_mamba(u)
        aux = {}
        if self.local is not None:
            # 3. 在升维前执行 G -> alpha、U -> L、[G;L] -> beta -> G+beta*L。
            if return_aux:
                context, aux = self.local(u, context, self.height, self.width, True)
            else:
                context = self.local(u, context, self.height, self.width)
        spatial = self.spatial_up(context)  # Fs[B,N,D]，已包含可选的局部增强。
        if self.fusion == "spatial":
            fused = spatial
        else:
            # serial 只用于消融；主模型的通道分支直接接收 X，不接收 Fs。
            channel_input = spatial if self.fusion == "serial" else x
            # 交换位置轴与通道轴后，通道成为序列步。在每个通道内先压缩其空间响应，再沿通道序列扫描。
            v = self.channel_norm(self.channel_down(channel_input.transpose(1, 2)))
            channel = self.channel_up(self.channel_mamba(v)).transpose(1, 2)
            if self.fusion == "serial":
                fused = channel
            elif self.fusion=="aff":
                a=spatial.transpose(1,2).reshape_as(image)
                b=channel.transpose(1,2).reshape_as(image)
                fused=self.aff(a,b).flatten(2).transpose(1,2)
            else:
                # 4. 由两路联合响应产生 g[B,N,1]，不是病灶概率或分割掩膜。
                g = torch.sigmoid(self.branch_gate(torch.cat((spatial, channel), dim=-1))) if (
                    self.fusion in {"gated", "shared"}) else spatial.new_full((*spatial.shape[:2], 1), 0.5)
                if self.fusion == "shared":
                    # A2-G 从第一步训练开始就共享同一图的门值。只平均位置轴 N，
                    # 不跨患者或阶段。保留梯度，门控网络、参数量与 A3 相同。
                    g = g.mean(dim=1, keepdim=True).expand_as(g)
                # 两路均已还原至相同的位置和通道坐标。每个位置产生一个 g，沿该位置的全部通道广播。
                fused = g * spatial + (1 - g) * channel
                if return_aux:
                    aux["g"] = g
        # 5. Y=X+Po(F)，保持尺寸后交回 classifier.py，继续后续卷积阶段。
        result = (x + self.output_projection(fused)).transpose(1, 2).reshape_as(image)
        return (result, aux) if return_aux else result
