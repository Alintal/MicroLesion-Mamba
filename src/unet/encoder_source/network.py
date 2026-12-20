"""U-Net 五级编码器上的整图对照与双分支 Mamba。输入为预处理后的 256×256 影像。"""
from torch import nn
from torch.nn import functional as F


def double_conv(in_channels, out_channels):
    """同一分辨率上连续做两次 3×3 卷积。池化放在下一编码阶段的入口。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(),
    )


class EncoderClassifier(nn.Module):
    widths = (48, 96, 192, 384, 768)

    def __init__(self, architecture):
        super().__init__()
        from models.mamba_block import SpatialChannelMamba
        if architecture not in ("plain", "gated"):
            raise ValueError(f"Unknown U-Net encoder configuration {architecture}")
        self.blocks = nn.ModuleList(double_conv(a, b) for a, b in
                                    zip((3,) + self.widths[:-1], self.widths))
        # 先初始化两组共有的卷积和分类头，以便同种子下共享部分具有相同初值。
        self.head = nn.Linear(768, 1)
        self.mixers = nn.ModuleDict()
        if architecture == "gated":
            for stage, channels, side in (("E4", 384, 32), ("E5", 768, 16)):
                self.mixers[stage] = SpatialChannelMamba(
                    channels, side, side, fusion="gated", local_mode="none",
                    d_state=16, expand=2, d_conv=4, backend="auto", chunk_size=64)

    def _encode(self, x, capture):
        taps = {}
        for number, block in enumerate(self.blocks, start=1):
            if number > 1:
                x = F.max_pool2d(x, 2)
            x = block(x)
            stage = f"E{number}"
            if stage in self.mixers:
                # 更新 x 使 E4 门控后的特征真正进入 E5，E5 门控后的特征真正进入分类头。
                if capture:
                    x, aux = self.mixers[stage](x, return_aux=True)
                    taps[stage] = aux
                else:
                    x = self.mixers[stage](x)
        return self.head(x.mean((2, 3))), taps

    def forward(self, x):
        """整图训练只用类别标签，输出每幅图像一个恶性 logit。"""
        return self._encode(x, False)[0]

    def local_inputs(self, x):
        """一次冻结前向同时供给整图分数与定位所需的三个空间 token 张量。"""
        if not self.mixers:
            raise ValueError("The plain encoder has no Mamba spatial intermediates")
        logit, taps = self._encode(x, True)
        return (logit, taps["E4"]["spatial_u"], taps["E5"]["spatial_u"],
                taps["E5"]["spatial_context"])
