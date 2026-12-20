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
from .lesion_evidence import LesionEvidence
from .local_morphology import LocalMorphology, image_fields


@dataclass
class ModelConfig:
    """保存网络结构约定；同一配置用于训练、检查点恢复和最终分类。"""

    input_size: int = 256
    stages: list[int] = field(default_factory=lambda: [2, 3])
    fusion: str = "gated"
    local_mode: str = "dynamic_gated"
    d_state: int = 16
    expand: int = 2
    d_conv: int = 4
    kernels: int = 4
    backend: str = "auto"
    chunk_size: int = 64
    control_source: str = "context"
    router_statistic: str = "mean"
    evidence_mode: str = "none"

    def __post_init__(self):
        """提前拒绝无效尺寸、插入位置及方法开关，避免创建含糊的网络。"""
        if self.input_size < 32 or self.input_size % 32:
            raise ValueError("input_size must be a positive multiple of 32 (>=32).")
        if len(set(self.stages)) != len(self.stages) or not set(self.stages).issubset({2, 3}):
            raise ValueError("stages must be [], [2], [3], or [2,3].")
        if self.fusion not in {"spatial", "serial", "fixed", "gated"}:
            raise ValueError("Invalid fusion configuration.")
        if self.evidence_mode not in {"none", "dynamic", "uniform", "static", "morph_dynamic", "morph_static"}:
            raise ValueError("Invalid local evidence readout.")
        if self.evidence_mode.startswith("morph_") and 2 not in self.stages:
            raise ValueError("The morphology decoder requires stage 2 and stage 3.")
        if self.evidence_mode != "none" and (3 not in self.stages or self.fusion != "gated" or self.local_mode != "none"):
            raise ValueError("The stage-3 evidence readout uses a gated A3 backbone.")
        if self.local_mode not in {"none", "static", "mean", "dynamic", "dynamic_gated", "dynamic_scaled"}:
            raise ValueError("Invalid local enhancement configuration.")
        if self.backend not in {"auto", "torch", "cuda", "sequential"}:
            raise ValueError("Invalid selective-scan backend.")
        if min(self.d_state, self.expand, self.d_conv, self.kernels, self.chunk_size) < 1:
            raise ValueError("Model hyperparameters must be positive.")
        if self.control_source not in {"context", "input"}:
            raise ValueError("control_source must be context or input.")
        if self.router_statistic not in {"mean", "mean_std", "lesion_mean", "lesion_weighted", "lesion_write", "lesion_shuffle"}:
            raise ValueError("Unknown kernel router statistic.")
        if self.router_statistic.startswith("lesion_") and (
                self.local_mode != "dynamic_scaled" or self.control_source != "context" or not self.stages):
            raise ValueError("Lesion routing requires an enabled spatial-context dynamic_scaled path.")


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
        for key in ("input_size", "stages", "evidence_mode"):
            options.pop(key)
        for stage in self.config.stages:
            # ResNet-18：layer2 为128通道、1/8尺寸；layer3 为256通道、1/16尺寸。
            size = self.config.input_size // (2 ** (stage + 1))
            self.modules_by_stage[str(stage)] = SpatialChannelMamba(2 ** (stage + 5), size, size, **options)
        self.head = nn.Linear(512, 1)  # 输出分类分数，训练时交给 BCEWithLogitsLoss。
        if self.config.evidence_mode != "none":
            third = self.modules_by_stage["3"]
            width = third.spatial_norm.normalized_shape[0]
            if self.config.evidence_mode.startswith("morph_"):
                fine_width = self.modules_by_stage["2"].spatial_norm.normalized_shape[0]
                third.local_evidence = LocalMorphology(fine_width,width,self.config.evidence_mode=="morph_dynamic")
            else:
                third.local_evidence = LesionEvidence(width, self.config.evidence_mode)

    def forward_features(self, x: Tensor, return_aux: bool = False):
        """影像经卷积与优化块生成末端特征；256输入时返回 [B,512,8,8]。"""
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, self.config.input_size, self.config.input_size):
            raise ValueError(f"Classifier expects [B,3,{self.config.input_size},{self.config.input_size}].")
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer1(x)
        aux = {}
        for stage in (2, 3, 4):
            x = getattr(net, f"layer{stage}")(x)
            if str(stage) in self.modules_by_stage:
                # 这里实际调用 mamba_block.py 的 forward，而非只提取旁路引导特征。
                block = self.modules_by_stage[str(stage)]
                if return_aux:
                    x, aux[f"stage{stage}"] = block(x, return_aux=True)
                else:
                    x = block(x)
        return (x, aux) if return_aux else x

    def forward(self, x: Tensor, return_aux: bool = False):
        """末端特征沿 H、W 平均后读出 [B,1]；训练和预测使用同一条特征路径。"""
        if return_aux or self.config.evidence_mode != "none":
            features, aux = self.forward_features(x, True)
            score = self.head(features.mean(dim=(2, 3)))
            if self.config.evidence_mode != "none":
                stage = aux["stage3"]
                expert = self.modules_by_stage["3"].local_evidence
                if self.config.evidence_mode.startswith("morph_"):
                    gray, valid = image_fields(x)
                    position = expert.locate(aux["stage2"]["spatial_u"],stage["spatial_u"],stage["spatial_context"],gray)
                    local = expert.score(expert.describe(position.sigmoid(),gray,valid))
                else:
                    local, position = expert(stage["spatial_u"], stage["spatial_context"])
                stage.update(local_score=local, position_logits=position)
                score = score + 0.5 * local
            return (score, aux) if return_aux else score
        return self.head(self.forward_features(x).mean(dim=(2, 3)))

    @torch.inference_mode()
    def predict_proba(self, x: Tensor) -> Tensor:
        """eval 模式下的便捷概率接口；正式批量预测由 engine.predict_rows 调用。"""
        if self.training:
            raise RuntimeError("Call model.eval() before predict_proba().")
        return self(x).sigmoid()
