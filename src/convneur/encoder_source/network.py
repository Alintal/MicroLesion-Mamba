"""ConvNeur-M1 的原始四阶段主干、二分类头及论文两级空间–通道 Mamba 接口。"""
from torch import nn
from model import build_model
from models.mamba_block import SpatialChannelMamba


class EncoderClassifier(nn.Module):
    # 256 像素输入在 S2、S3 的原生特征，与论文定位器的两级坐标相同。
    taps = (("S2", 80, 32), ("S3", 160, 16))
    fine_width, coarse_width = 80 // 3, 160 // 3

    def __init__(self, architecture):
        super().__init__()
        if architecture not in ("plain", "gated"):
            raise ValueError(architecture)
        self.backbone = build_model("m1")
        # 两组从同一随机种子初始化相同的主干和二分类头，然后才创建附加模块。
        self.backbone.head = nn.Linear(self.backbone.head.in_features, 1)
        self.mixers = nn.ModuleDict()
        if architecture == "gated":
            for name, channels, side in self.taps:
                self.mixers[name] = SpatialChannelMamba(channels, side, side,
                    fusion="gated", local_mode="none", d_state=16, expand=2,
                    d_conv=4, backend="auto", chunk_size=64)

    def _encode(self, x, capture):
        # 沿用作者的跨层记忆传递规则。记忆仅在本次前向内流动，每批重新初始化。
        memory = None
        features = {}
        for index, (downsample, stage) in enumerate(zip(
                self.backbone.downsample_layers, self.backbone.stages), start=1):
            x = downsample(x)
            for block in stage:
                x, memory = block(x, memory)
            name = f"S{index}"
            if name in self.mixers:
                if capture:
                    x, features[name] = self.mixers[name](x, return_aux=True)
                else:
                    x = self.mixers[name](x)
        logit = self.backbone.head(self.backbone.norm(x.mean(dim=(-2, -1))))
        return logit, features

    def forward(self, x):
        if not self.mixers:
            return self.backbone(x)
        return self._encode(x, False)[0]

    def local_inputs(self, x):
        """同一次冻结前向取得整图分数和三个中间量，供第四章支路预测病灶。"""
        if not self.mixers:
            raise ValueError("Localization uses the gated encoder.")
        logit, features = self._encode(x, True)
        return (logit, features["S2"]["spatial_u"], features["S3"]["spatial_u"],
                features["S3"]["spatial_context"])
