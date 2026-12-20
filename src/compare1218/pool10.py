import torch
from torch import nn
class MultiGranularityPooling(nn.Module):
    """Configurable global statistics followed by a residual MLP."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_classes: int = 2,
        dropout: float = 0.4,
        statistics: tuple[str, ...] = ("avg", "max", "std"),
    ) -> None:
        super().__init__()
        valid_statistics = {"avg", "max", "std", "skew"}
        if not statistics or len(set(statistics)) != len(statistics):
            raise ValueError("statistics must contain one or more unique entries")
        if not set(statistics) <= valid_statistics:
            raise ValueError("statistics entries must be avg, max, std, or skew")
        self.statistics = tuple(statistics)
        self.proj = nn.Sequential(
            nn.Linear(in_features * len(self.statistics), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    @staticmethod
    def pool(
        features: torch.Tensor,
        statistics: tuple[str, ...] = ("avg", "max", "std"),
    ) -> torch.Tensor:
        flattened = features.flatten(2)
        average = flattened.mean(dim=-1)
        pooled = []
        for statistic in statistics:
            if statistic == "avg":
                pooled.append(average)
            elif statistic == "max":
                pooled.append(flattened.amax(dim=-1))
            elif statistic == "std":
                pooled.append(flattened.std(dim=-1, correction=0))
            elif statistic == "skew":
                centered = flattened - average.unsqueeze(-1)
                scale = flattened.std(dim=-1, correction=0).clamp_min(1e-6)
                pooled.append(centered.pow(3).mean(dim=-1) / scale.pow(3))
            else:
                raise ValueError(f"Unsupported pooling statistic: {statistic}")
        return torch.cat(pooled, dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.proj(self.pool(features, self.statistics))
        hidden = hidden + self.residual_block(hidden)
        return self.classifier(hidden)
