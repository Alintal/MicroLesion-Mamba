"""从已生成的同一批预测绘图；只用于结果展示，不反过来参与模型选择。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 后续服务器绘图不要求桌面窗口。
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay


def plot_predictions(rows, output_dir, threshold):
    """保存 ROC/PR 与混淆矩阵的 PNG/PDF；单类数据不绘制没有比较意义的曲线。"""
    output = Path(output_dir)
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([float(r["probability"]) for r in rows])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 240})
    if len(np.unique(y)) == 2:
        for name, display in (("roc", RocCurveDisplay), ("precision_recall", PrecisionRecallDisplay)):
            fig, ax = plt.subplots(figsize=(4.6, 4.0), constrained_layout=True)
            display.from_predictions(y, p, ax=ax, name="Optimized Mamba")
            ax.set_title(f"{name.replace('_', ' ').upper()} (n={len(y)})")
            fig.savefig(output / f"{name}.png")
            fig.savefig(output / f"{name}.pdf")
            plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.6, 4.0), constrained_layout=True)
    ConfusionMatrixDisplay.from_predictions(y, p >= threshold, labels=[0, 1],
                                             display_labels=["Benign", "Malignant"], ax=ax, colorbar=False)
    ax.set_title(f"Threshold={threshold:.4f}, n={len(y)}")
    fig.savefig(output / "confusion_matrix.png")
    fig.savefig(output / "confusion_matrix.pdf")
    plt.close(fig)
