"""组装实际参与良恶性分类的完整网络，而非冻结的预训练教师。

train.py 创建本类；engine.py 通过 model(images) 触发 forward；
utils/checkpoint.py 重建并严格恢复本类，供 evaluate.py/predict.py 使用。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
from torch import Tensor, nn
from torchvision.models import resnet18

from .mamba_block import SpatialChannelMamba
from .conv_control import LocalSequenceConv


@dataclass
class ModelConfig:
    """保存网络结构约定；同一配置用于训练、检查点恢复和最终分类。"""

    input_size: int = 256
    stages: list[int] = field(default_factory=lambda: [2, 3])
    fusion: str = "gated"
    sequence_op: str = "mamba"  # conv 为局部卷积对照，历史权重默认 Mamba。
    local_mode: str = "dynamic_gated"
    d_state: int = 16
    expand: int = 2
    d_conv: int = 4
    kernels: int = 4
    backend: str = "auto"
    chunk_size: int = 64
    control_source: str = "context"

    def __post_init__(self):
        """提前拒绝无效尺寸、插入位置及方法开关，避免创建含糊的网络。"""
        if self.input_size < 32 or self.input_size % 32:
            raise ValueError("input_size must be a positive multiple of 32 (>=32).")
        if len(set(self.stages)) != len(self.stages) or not set(self.stages).issubset({2, 3, 4}):
            raise ValueError("use distinct stages selected from 2, 3 and 4.")
        if self.sequence_op not in {"mamba", "conv"}:
            raise ValueError("unknown sequence operator")
        if self.fusion not in {"spatial", "serial", "fixed", "gated", "shared", "cbam", "coord", "aff"}:
            raise ValueError("Invalid fusion configuration.")
        if self.local_mode not in {"none", "static", "mean", "dynamic", "dynamic_gated"}:
            raise ValueError("Invalid local enhancement configuration.")
        if self.backend not in {"auto", "torch", "cuda", "sequential"}:
            raise ValueError("Invalid selective-scan backend.")
        if min(self.d_state, self.expand, self.d_conv, self.kernels, self.chunk_size) < 1:
            raise ValueError("Model hyperparameters must be positive.")
        if self.control_source not in {"context", "input"}:
            raise ValueError("control_source must be context or input.")


class LesionMambaClassifier(nn.Module):
    """卷积载体 + 两处 SpatialChannelMamba + GAP + 单 logit 分类头。"""

    def __init__(self, config: ModelConfig | dict | None = None):
        """从头构建完整分类器；不同阶段使用独立模块参数，不加载外部权重。"""
        super().__init__()
        self.config = ModelConfig(**config) if isinstance(config, dict) else (config or ModelConfig())
        # 不调用整体 apply(init)：这会覆盖 Mamba 的 dt/A/D 专用初始化。
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.modules_by_stage = nn.ModuleDict()
        options = asdict(self.config)
        for key in ("input_size", "stages", "sequence_op"):
            options.pop(key)
        for stage in self.config.stages:
            # 256 输入对应 layer2/3/4 的 32/16/8 网格，分别为 128/256/512 通道。
            size = self.config.input_size // (2 ** (stage + 1))
            channels=2**(stage+5)
            if self.config.fusion in ('cbam','coord'):
                from .cbam import CBAM
                from .coord import CoordAtt
                self.modules_by_stage[str(stage)] = CBAM(channels) if self.config.fusion=='cbam' else CoordAtt(channels,channels)
                continue
            self.modules_by_stage[str(stage)] = SpatialChannelMamba(2 ** (stage + 5), size, size, **options)
        self.head = nn.Linear(512, 1)  # 输出分类分数，训练时交给 BCEWithLogitsLoss。

        # 等共同参数全部初始化后才替换递推模块。这样同种子 C1 与 A3 的
        # 主干、门控、分类头和未替换的投影初值逐元素相同。
        if self.config.sequence_op == "conv":
            for block in self.modules_by_stage.values():
                for name in ("spatial_mamba", "channel_mamba"):
                    if hasattr(block, name):
                        setattr(block, name, LocalSequenceConv(getattr(block, name)))

    def forward_features(self, x: Tensor, return_aux: bool = False):
        """影像经卷积与优化块生成末端特征；256输入时返回 [B,512,8,8]。"""
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, self.config.input_size, self.config.input_size):
            raise ValueError(f"Classifier expects [B,3,{self.config.input_size},{self.config.input_size}].")
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer1(x)
        aux = {}
        # 按配置在残差阶段末端接入。S4 在 8×8 网格处理后再进入全局平均池化。
        for stage in (2, 3, 4):
            x = getattr(net, f"layer{stage}")(x)
            if str(stage) in self.modules_by_stage:
                # 这里实际调用 mamba_block.py 的 forward，而非只提取旁路引导特征。
                block = self.modules_by_stage[str(stage)]
                if return_aux and self.config.fusion in ('cbam','coord'):
                    raise ValueError("Use output hooks for attention controls")
                if return_aux:
                    x, aux[f"stage{stage}"] = block(x, return_aux=True)
                else:
                    x = block(x)
        return (x, aux) if return_aux else x

    def forward(self, x: Tensor, return_aux: bool = False):
        """末端特征沿 H、W 平均后读出 [B,1]；训练和预测使用同一条特征路径。"""
        if return_aux:
            features, aux = self.forward_features(x, True)
            return self.head(features.mean(dim=(2, 3))), aux
        return self.head(self.forward_features(x).mean(dim=(2, 3)))

    @torch.inference_mode()
    def predict_proba(self, x: Tensor) -> Tensor:
        """eval 模式下的便捷概率接口；正式批量预测由 engine.predict_rows 调用。"""
        if self.training:
            raise RuntimeError("Call model.eval() before predict_proba().")
        return self(x).sigmoid()
