"""论文两项创新的核心模块，供完整分类器在 layer2、layer3 后调用。

外部接口：[B,D,H,W] -> [B,D,H,W]；内部统一使用行优先位置序列。
第一项创新：独立的空间/通道 Mamba 并行建模，用位置级 g 互补融合。
第二项创新：空间上下文生成样本级动态核，用位置通道级 beta 注入局部信息。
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
                 control_source: str = "context", router_statistic: str = "mean"):
        """建立基础核库、核权重生成器及可选的局部门控；width 对应瓶颈宽度 d。"""
        super().__init__()
        if mode not in {"static", "mean", "dynamic", "dynamic_gated", "dynamic_scaled"}:
            raise ValueError(f"Unknown local mode {mode}")
        if kernels < 1 or control_source not in {"context", "input"}:
            raise ValueError("Invalid kernel count / control source.")
        if router_statistic not in {"mean", "mean_std", "lesion_mean", "lesion_weighted", "lesion_write", "lesion_shuffle"}:
            raise ValueError("Unknown router statistic.")
        guided = router_statistic.startswith("lesion_")
        if guided and (mode != "dynamic_scaled" or control_source != "context"):
            raise ValueError("Lesion routing requires a scaled dynamic kernel driven by spatial context.")
        self.mode, self.width, self.control_source = mode, width, control_source
        self.router_statistic = router_statistic
        count = 1 if mode == "static" else kernels
        self.kernel_bank = nn.Parameter(torch.empty(count, width, 1, 3, 3))
        # 每个通道使用 3x3 邻域，初始化的 fan_in=9；基础核本身也是可训练参数。
        nn.init.uniform_(self.kernel_bank, -1 / math.sqrt(9), 1 / math.sqrt(9))
        if mode in {"dynamic", "dynamic_gated", "dynamic_scaled"}:
            # d -> q -> K：生成样本级组合分数，softmax 在 forward 中沿 K 归一化。
            q = max(4, width // 4)
            self.kernel_router = nn.Sequential(nn.Linear(width, q), nn.GELU(), nn.Linear(q, count))
        if mode in {"dynamic_gated", "dynamic_scaled"}:
            # [G;L] 的最后一维为 2d，输出 d 个 beta，实现逐位置逐通道控制。
            self.local_gate = nn.Linear(2 * width, width, bias=True)
            nn.init.zeros_(self.local_gate.bias)
        if mode == "dynamic_scaled":
            # 每个插入阶段独享一个标量。零初值使首次前向严格保留 A3 的空间上下文。
            self.writeback_scale = nn.Parameter(torch.zeros(()))
        self.position_guide = None
        if guided:
            # 两组拥有相同位置头；初值对应均匀权重，真实掩膜仅在训练损失中使用。
            self.position_guide = nn.Sequential(nn.LayerNorm(width, elementwise_affine=False), nn.Linear(width, 1))
            nn.init.zeros_(self.position_guide[-1].weight)
            nn.init.zeros_(self.position_guide[-1].bias)

    def forward(self, u: Tensor, context: Tensor, height: int, width: int,
                return_aux: bool = False):
        """接收对齐的 U、G[B,H*W,d]，将局部残差写回 G。dynamic_scaled 另乘阶段系数。"""
        batch, length, channels = u.shape
        if context.shape != u.shape or height * width != length or channels != self.width:
            raise ValueError("Local enhancement requires aligned [B,H*W,d] inputs.")
        position_logits = None
        if self.mode in {"static", "mean"}:
            alpha = u.new_full((batch, self.kernel_bank.shape[0]), 1 / self.kernel_bank.shape[0])
        else:
            # 沿位置平均，不沿批次平均：整图控制描述仍然对每幅影像独立计算。
            source = context if self.control_source == "context" else u
            descriptor = source.mean(dim=1)
            if self.position_guide is not None and (self.router_statistic != "lesion_mean" or return_aux):
                position_logits = self.position_guide(context)
                if self.router_statistic == "lesion_weighted":
                    # 在每幅图内部按预测 q 归一化，稳定计算 q / sum(q)。
                    weights = F.logsigmoid(position_logits.float()).softmax(dim=1)
                    descriptor = (weights * source.float()).sum(dim=1).to(source.dtype)
            if self.router_statistic == "mean_std":
                # 同一通道的均值加空间总体标准差，维度和路由器参数量保持相同。
                descriptor = descriptor + source.std(dim=1, unbiased=False)
            alpha = self.kernel_router(descriptor).softmax(dim=-1)
        # 先交换位置轴/通道轴，再恢复 H、W，避免直接 reshape 打乱空间对应。
        image = u.transpose(1, 2).reshape(batch, channels, height, width)
        local = dynamic_depthwise_conv2d(image, self.kernel_bank, alpha).flatten(2).transpose(1, 2)
        # beta[B,N,d] 调节局部残差；它不同于外层 g[B,N,1] 的分支比例。
        beta = torch.sigmoid(self.local_gate(torch.cat((context, local), dim=-1))) if (
            self.mode in {"dynamic_gated", "dynamic_scaled"}) else torch.ones_like(local)
        residual = beta * local
        if self.router_statistic in {"lesion_write", "lesion_shuffle"}:
            # 图内权重平均为 1，对照保持完全相同的权重分布并打乱其坐标。
            weights = F.logsigmoid(position_logits.float()).softmax(dim=1) * length
            if self.router_statistic == "lesion_shuffle":
                perm = torch.randperm(length, generator=torch.Generator().manual_seed(90217 + length))
                weights = weights.index_select(1, perm.to(weights.device))
            residual = residual * weights.to(residual.dtype)
        if self.mode == "dynamic_scaled":
            residual = self.writeback_scale * residual
        enhanced = context + residual
        if return_aux:
            aux = {"alpha": alpha, "beta": beta, "local": local, "context": context}
            if position_logits is not None:
                aux["position_logits"] = position_logits.transpose(1, 2).reshape(batch, 1, height, width)
            return enhanced, aux
        return enhanced


class SpatialChannelMamba(nn.Module):
    """完整优化块：空间分支内部做局部增强，外部与通道分支融合并残差输出。

    输入/输出均为 [B,D,H,W]。N<->m 投影依赖固定的 H、W，换分辨率需重建网络。
    fusion 的 spatial/serial/fixed/gated 对应 A0/A1/A2/A3；
    local_mode 的 none/static/mean/dynamic/dynamic_gated 对应 B0/B1/B2/B3/B4。
    默认 gated + dynamic_gated 即论文的完整模型。
    """

    def __init__(self, channels: int, height: int, width: int, fusion: str = "gated",
                 local_mode: str = "dynamic_gated", d_state: int = 16, expand: int = 2,
                 d_conv: int = 4, backend: str = "auto", chunk_size: int = 64,
                 kernels: int = 4, control_source: str = "context", router_statistic: str = "mean"):
        """按当前插入阶段的 D、H、W，独立建立两路 Mamba 及其投影和门控。"""
        super().__init__()
        if fusion not in {"spatial", "serial", "fixed", "gated"}:
            raise ValueError(f"Unknown fusion {fusion}")
        if min(channels, height, width) < 1:
            raise ValueError("Module dimensions must be positive.")
        self.channels, self.height, self.width = channels, height, width
        self.fusion = fusion
        # N=H*W；d 压缩空间分支的通道，m 压缩通道分支的空间描述。
        n, d, m = height * width, max(2, channels // 3), max(2, height * width // 8)
        mixer = dict(d_state=d_state, expand=expand, d_conv=d_conv, backend=backend, chunk_size=chunk_size)
        # 空间序列长度是 N、表示宽度是 d；Ms 包含完整 Mamba 内部运算。
        self.spatial_down = nn.Linear(channels, d, bias=False)
        self.spatial_norm = nn.LayerNorm(d)
        self.spatial_mamba = MambaMixer(d, **mixer)
        self.spatial_up = nn.Linear(d, channels, bias=False)
        self.local = None if local_mode == "none" else DynamicLocalEnhancement(
            d, local_mode, kernels, control_source, router_statistic)
        if fusion != "spatial":
            # 轴交换后以 D 为序列长度，以 m 为表示宽度；Mc 与 Ms 参数完全独立。
            self.channel_down = nn.Linear(n, m, bias=False)
            self.channel_norm = nn.LayerNorm(m)
            self.channel_mamba = MambaMixer(m, **mixer)
            self.channel_up = nn.Linear(m, n, bias=False)
        if fusion == "gated":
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
            v = self.channel_norm(self.channel_down(channel_input.transpose(1, 2)))
            channel = self.channel_up(self.channel_mamba(v)).transpose(1, 2)
            if self.fusion == "serial":
                fused = channel
            else:
                # 4. 由两路联合响应产生 g[B,N,1]，不是病灶概率或分割掩膜。
                g = torch.sigmoid(self.branch_gate(torch.cat((spatial, channel), dim=-1))) if (
                    self.fusion == "gated") else spatial.new_full((*spatial.shape[:2], 1), 0.5)
                fused = g * spatial + (1 - g) * channel
                if return_aux:
                    aux["g"] = g
        # 5. Y=X+Po(F)，保持尺寸后交回 classifier.py，继续后续卷积阶段。
        result = (x + self.output_projection(fused)).transpose(1, 2).reshape_as(image)
        if return_aux:
            aux["spatial_u"] = u
            aux["spatial_context"] = aux.get("context", context)
        return (result, aux) if return_aux else result
