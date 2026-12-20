"""完整分类器的检查点协议；连接 train.py 的保存与 evaluate/predict.py 的恢复。

best 用于最终分类；last 额外保留续训状态。只恢复一个分类头不能替代完整模型。
"""

from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from network import EncoderClassifier


def capture_rng() -> dict:
    """保存 Python、NumPy、CPU/CUDA 随机流；NumPy 状态转成可安全序列化的列表。"""
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=[n[0], n[1].tolist(), n[2], n[3], n[4]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state: dict):
    """轮边界续训时恢复随机流，避免模型恢复了但后续采样/增强序列被重置。"""
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def save_checkpoint(path: str | Path, payload: dict):
    """先写同目录临时文件，再替换目标路径，避免中断时留下写到一半的检查点。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save({"format_version": 1, "architecture": payload["config"]["model"]["architecture"], **payload}, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_checkpoint(path: str | Path) -> dict:
    """读取本工程格式并检查结构身份和类别映射；拒绝把其他网络权重当作本模型。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("architecture") not in ("plain", "gated") or checkpoint["architecture"] != checkpoint["config"]["model"]["architecture"]:
        raise ValueError("This is not a supported complete lesion-Mamba checkpoint. Legacy MAE/ViT weights are incompatible.")
    for key in ("model_state_dict", "config", "preprocessing", "label_map", "data_fingerprints"):
        if key not in checkpoint:
            raise ValueError(f"Incomplete classifier checkpoint: missing {key}")
    if checkpoint["label_map"] != {"benign": 0, "malignant": 1}:
        raise ValueError("Unexpected class mapping.")
    return checkpoint


def restore_model(path: str | Path, device: torch.device | str = "cpu", backend: str | None = None):
    """按保存配置重建完整分类器，strict=True 恢复其全部参数，再置为 eval。

    创建分类器时自动创建 SpatialChannelMamba；无须预测入口手工重建每个分支。
    返回 (model, checkpoint)，调用方据 checkpoint 恢复预处理与标签规则。
    """
    checkpoint = load_checkpoint(path)
    model_config = dict(checkpoint["config"]["model"])
    if backend is not None:
        # 只切换扫描求值后端，不变更权重键、网络结构及分类头。
        model_config["backend"] = backend
    model = EncoderClassifier(model_config["architecture"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint
