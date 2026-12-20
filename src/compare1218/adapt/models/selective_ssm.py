"""空间/通道分支共同使用的完整 Mamba-1 混合层，两个实例参数独立。

本文件负责 Mamba 内部计算；第三、第四章的外部投影、动态二维卷积与门控
位于 mamba_block.py。torch/sequential/cuda 后端改变求值方式，不改变参数接口。

Equations and initialization follow the official Mamba-1 implementation:
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py

This module includes the input/output projections, causal depthwise 1-D
convolution, input-dependent delta/B/C, diagonal state transition and SiLU gate.
The torch backend computes the same recurrence using chunked affine prefixes;
it is a correctness/portability backend, not the fused CUDA performance baseline.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _cuda_scan():
    """延迟导入可选的官方 CUDA 扫描；缺少扩展时不影响 torch 参考后端。"""
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except (ImportError, OSError):
        return None
    return selective_scan_fn


def selective_scan_torch(
    u: Tensor, delta: Tensor, a: Tensor, b: Tensor, c: Tensor, skip: Tensor,
    delta_bias: Tensor, *, chunk_size: int = 64, sequential: bool = False,
) -> Tensor:
    """原生 PyTorch 选择性状态递推，保留对所有输入与状态参数的梯度。

    u,delta: [B,L,E]；A:[E,S]；B,C:[B,L,S]；返回 [B,L,E]。
    此处 B/C 是状态读写系数，与外部批量大小 B、通道分支表示的命名不同。

    h_t = exp(delta_t*A) h_(t-1) + delta_t * B_t * u_t
    y_t = sum_s(C_t * h_t) + D * u_t; h_0 = 0 per image.
    No division by cumulative products (which can underflow) is used.
    """
    if u.ndim != 3 or u.shape != delta.shape or u.shape[1] == 0:
        raise ValueError("Expected matching nonempty [batch,length,inner] u/delta.")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    # 指数与递推在 FP32 执行；双精度校验输入保留 FP64，最后转回 u 的类型。
    with torch.autocast(device_type=u.device.type, enabled=False):
        uf = u.to(dtype)
        dt = F.softplus(delta.to(dtype) + delta_bias.to(dtype))
        af, bf, cf = a.to(dtype), b.to(dtype), c.to(dtype)
        # 每次前向从零状态开始；不在不同图像或患者之间延续隐藏状态。
        state = torch.zeros(u.shape[0], u.shape[2], a.shape[1], device=u.device, dtype=dtype)
        outputs = []
        if sequential:
            # 小张量逐步参考：严格依序计算 h_t，供后续与分块结果比对。
            for t in range(u.shape[1]):
                state = torch.exp(dt[:, t, :, None] * af) * state + (
                    dt[:, t, :, None] * bf[:, t, None, :] * uf[:, t, :, None]
                )
                outputs.append((state * cf[:, t, None, :]).sum(-1))
            y = torch.stack(outputs, dim=1)
        else:
            # 把 h_t=a_t*h_(t-1)+b_t 视为仿射变换，分块并行复合前缀。
            for start in range(0, u.shape[1], chunk_size):
                sl = slice(start, start + chunk_size)
                aa = torch.exp(dt[:, sl, :, None] * af)
                bb = dt[:, sl, :, None] * bf[:, sl, None, :] * uf[:, sl, :, None]
                # (a2,b2)复合(a1,b1)=(a2*a1, b2+a2*b1)，无需累计乘积相除。
                offset = 1
                while offset < aa.shape[1]:
                    next_b = torch.cat((bb[:, :offset], bb[:, offset:] + aa[:, offset:] * bb[:, :-offset]), 1)
                    aa = torch.cat((aa[:, :offset], aa[:, offset:] * aa[:, :-offset]), 1)
                    bb = next_b
                    offset *= 2
                states = bb + aa * state[:, None]
                outputs.append((states * cf[:, sl, None, :]).sum(-1))
                state = states[:, -1]  # 仅把同一图像的块末状态传入下一块，不 detach。
            y = torch.cat(outputs, dim=1)
        return (y + skip.to(dtype) * uf).to(u.dtype)


class MambaMixer(nn.Module):
    """完整 Mamba-1：投影、因果卷积、输入相关状态更新、内部门控与输出投影。"""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2,
                 d_conv: int = 4, backend: str = "auto", chunk_size: int = 64):
        """d_model 是当前序列表示宽度；d_state 是每个内部通道的状态宽度。"""
        super().__init__()
        if min(d_model, d_state, expand, d_conv, chunk_size) < 1:
            raise ValueError("Mamba dimensions must be positive.")
        if backend not in {"auto", "torch", "cuda", "sequential"}:
            raise ValueError(f"Unknown Mamba backend: {backend}")
        self.d_model, self.d_state = d_model, d_state
        self.d_inner, self.dt_rank = expand * d_model, math.ceil(d_model / 16)
        self.backend, self.chunk_size = backend, chunk_size
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)  # 分出数据 u 与内部门控 z。
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)  # 生成 dt/B/C。
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        # 先采样正时间步，再用 softplus 反函数写入偏置，保留 Mamba 专用初始化。
        dt = torch.exp(torch.rand(self.d_inner) * math.log(0.1 / 0.001) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True
        # A=-exp(A_log) 使对角连续状态系数为负；D 是状态输出的数据直通系数。
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def resolved_backend(self, device: torch.device) -> str:
        """明确决定扫描后端；显式要求 cuda 却缺扩展时立即报错。"""
        if self.backend == "cuda":
            if device.type != "cuda" or _cuda_scan() is None:
                raise RuntimeError("backend=cuda requires CUDA and an installed compatible mamba-ssm extension.")
            return "cuda"
        if self.backend == "auto":
            return "cuda" if device.type == "cuda" and _cuda_scan() is not None else "torch"
        return self.backend

    def forward(self, x: Tensor) -> Tensor:
        """输入/输出均为 [B,L,d_model]；空间分支 L=N，通道分支 L=D。"""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"Mamba requires [B,L,{self.d_model}], received {tuple(x.shape)}")
        u, z = self.in_proj(x).chunk(2, dim=-1)
        # 对称 padding 后只取前 L 个输出，得到只依赖当前位置及之前输入的因果卷积。
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :x.shape[1]]).transpose(1, 2)
        # 输入投影在每个扫描步生成步长参数与状态写入、读出系数；两条分支各自持有独立的扫描器。
        dt_raw, b, c = self.x_proj(u).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.linear(dt_raw, self.dt_proj.weight)  # 偏置在扫描内部加一次，再做 softplus。
        a = -torch.exp(self.A_log.float())
        # 扫描后端只决定递推的执行方式。位置融合门控 g 在上层等两路特征对齐后计算。
        backend = self.resolved_backend(x.device)
        if backend == "cuda":
            # 官方算子采用 [B,E,L] 排列，完成同一递推及 SiLU(z) 内部门控。
            y = _cuda_scan()(
                u.transpose(1, 2).contiguous(), delta.transpose(1, 2).contiguous(), a,
                b.transpose(1, 2).contiguous(), c.transpose(1, 2).contiguous(), self.D.float(),
                z=z.transpose(1, 2).contiguous(), delta_bias=self.dt_proj.bias.float(), delta_softplus=True,
            ).transpose(1, 2)
        else:
            # torch/sequential 与 CUDA 分支共享同一套投影、A_log、D、dt_bias 参数。
            y = selective_scan_torch(u, delta, a, b, c, self.D, self.dt_proj.bias,
                                     chunk_size=self.chunk_size, sequential=backend == "sequential")
            y = y * F.silu(z)  # 此 z 门控是 Mamba 内部机制，不是论文新增的 g 或 beta。
        return self.out_proj(y)
