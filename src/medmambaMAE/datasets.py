"""分类数据层：只把影像与良恶性标签送给训练，患者号用于划分、采样和聚合。

prepare_data.py 复用本文件的解码/统计工具；train/evaluate/predict.py 创建数据集。
病灶掩膜由独立辅助清单管理，显式启用后只作为训练辅助目标。
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from utils.io import read_csv, sha256_file


@dataclass
class PreprocessConfig:
    """训练清单绑定的预处理常量；size 必须和完整分类器的 input_size 一致。"""

    size: int = 256
    mean: float = 0.5
    std: float = 0.25
    horizontal_flip: float = 0.5
    brightness: float = 0.1
    contrast: float = 0.1

    def __post_init__(self):
        """检查尺寸、归一化与增强参数的取值范围。"""
        if self.size < 1 or not 0 <= self.mean <= 1 or self.std <= 0:
            raise ValueError("Invalid preprocessing size, mean or std.")
        if not 0 <= self.horizontal_flip <= 1 or not 0 <= self.brightness <= 1 or not 0 <= self.contrast <= 1:
            raise ValueError("Augmentation strengths must be in [0,1].")


def read_grayscale(path: str | Path) -> np.ndarray:
    """按原始编码位深读取灰度到 [0,1]，拒绝不明确的强度编码，返回二维数组。"""
    with Image.open(path) as image:
        # 发布影像若为彩色，统一转亮度；不按每张图的最大值自行重定强度范围。
        if image.mode in {"RGB", "RGBA", "P", "CMYK", "LA"}:
            array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        else:
            original = np.asarray(image)
            if original.dtype == np.uint8:
                array = original.astype(np.float32) / 255.0
            elif original.dtype == np.uint16 or image.mode.startswith("I;16"):
                array = original.astype(np.float32) / 65535.0
            elif original.dtype == np.bool_:
                array = original.astype(np.float32)
            elif image.mode == "I" and original.min() >= 0 and original.max() <= 65535:
                array = original.astype(np.float32) / 65535.0
            elif np.issubdtype(original.dtype, np.floating) and original.min() >= 0 and original.max() <= 1:
                array = original.astype(np.float32)
            else:
                raise ValueError(f"Unsupported image intensity encoding: {path} ({image.mode}, {original.dtype})")
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError(f"Invalid grayscale image: {path}")
    return array.copy()


def decoded_hash(path: str | Path) -> str:
    """对解码后的灰度像素及形状取哈希，用于发现文件封装不同但内容相同的图像。"""
    array = read_grayscale(path)
    return hashlib.sha256(str(array.shape).encode() + array.astype("<f4").tobytes()).hexdigest()


class ImagePreprocessor:
    """保长宽比缩放、对称填充、归一化；只有训练模式执行指定随机增强。"""

    def __init__(self, config: PreprocessConfig, training: bool = False):
        """保留冻结的配置，不在验证或测试时重新估计归一化统计量。"""
        self.config, self.training = config, training

    def __call__(self, path: str | Path, mask_paths=()):
        """图像路径 -> [3,size,size]，三通道由同一超声灰度复制而来。"""
        cfg = self.config
        image = read_grayscale(path)
        h, w = image.shape
        scale = cfg.size / max(h, w)
        new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
        image = np.asarray(Image.fromarray(image).resize((new_w, new_h), Image.Resampling.BILINEAR)).copy()
        if mask_paths:
            union = np.zeros((h, w), dtype=bool)
            for mask_path in mask_paths:
                with Image.open(mask_path) as mask:
                    if mask.size != (w, h):
                        raise ValueError(f"Mask and image geometry differ: {mask_path}")
                    union |= np.asarray(mask.convert("L")) > 0
            mask_small = np.asarray(Image.fromarray(union.astype(np.float32)).resize(
                (new_w, new_h), Image.Resampling.BOX))
        if self.training:
            # 只在缩放后的有效影像区域施加增强，随后填充训练均值。
            if torch.rand(()).item() < cfg.horizontal_flip:
                image = image[:, ::-1].copy()
                if mask_paths:
                    mask_small = mask_small[:, ::-1]
            brightness = 1 + (torch.rand(()).item() * 2 - 1) * cfg.brightness
            contrast = 1 + (torch.rand(()).item() * 2 - 1) * cfg.contrast
            image = np.clip(((image - image.mean()) * contrast + image.mean()) * brightness, 0, 1)
        # 填充训练均值，使填充区域归一化后为0，不改变原图的几何比例。
        canvas = np.full((cfg.size, cfg.size), cfg.mean, dtype=np.float32)
        top, left = (cfg.size - new_h) // 2, (cfg.size - new_w) // 2
        canvas[top:top + new_h, left:left + new_w] = image
        tensor = torch.from_numpy((canvas - cfg.mean) / cfg.std)
        channels = tensor.unsqueeze(0).repeat(3, 1, 1)
        if not mask_paths:
            return channels
        # 两通道为病灶和有效背景的面积占比；填充区两者均为零。
        coverage = np.zeros((2, cfg.size, cfg.size), np.float32)
        region = coverage[:, top:top + new_h, left:left + new_w]
        region[0], region[1] = mask_small, 1.0 - mask_small
        return channels, torch.from_numpy(coverage)


class ManifestDataset(Dataset):
    """从显式 CSV 清单加载分类样本，避免 ImageFolder 将 mask 误当成类别图像。"""

    def __init__(self, manifest: str | Path, preprocess: PreprocessConfig,
                 training: bool = False, require_labels: bool = True, mask_manifest: str | Path | None = None):
        """检查清单字段和路径；预测可缺标签，训练必须具备核实的患者编号。"""
        self.manifest = Path(manifest).resolve()
        self.rows = read_csv(self.manifest)
        self.transform = ImagePreprocessor(preprocess, training)
        if not self.rows:
            raise ValueError(f"Empty manifest: {manifest}")
        seen = set()
        for row in self.rows:
            for key in ("image_id", "image_path", "patient_id"):
                if key not in row:
                    raise ValueError(f"Missing manifest column {key}")
            if not row["image_id"] or row["image_id"] in seen:
                raise ValueError("image_id must be nonempty and unique within a manifest.")
            seen.add(row["image_id"])
            path = Path(row["image_path"])
            row["image_path"] = str((self.manifest.parent / path).resolve() if not path.is_absolute() else path.resolve())
            if not Path(row["image_path"]).is_file():
                raise FileNotFoundError(row["image_path"])
            if "_mask" in Path(row["image_path"]).stem.lower():
                raise ValueError("Mask file found in the classification image manifest.")
            label = str(row.get("label", ""))
            if (require_labels and label not in {"0", "1"}) or (label and label not in {"0", "1"}):
                raise ValueError(f"Label must be 0 or 1: {row['image_id']}")
            if training and not row["patient_id"]:
                raise ValueError("Training requires verified patient IDs.")
        self.mask_paths = {}
        self.mask_content_sha256 = None
        if mask_manifest is not None:
            manifest_path = Path(mask_manifest).resolve()
            mask_rows = read_csv(manifest_path)
            by_id = {r["image_id"]: r for r in mask_rows}
            if len(by_id) != len(mask_rows) or set(by_id) != seen:
                raise ValueError("Training masks must match the image manifest one-to-one.")
            digest = hashlib.sha256()
            for row in self.rows:
                key = row["image_id"]
                record = by_id[key]
                paths = [(manifest_path.parent / p.strip()).resolve()
                         for p in record["mask_paths"].split(";") if p.strip()]
                if not paths or record["patient_id"] != row["patient_id"]:
                    raise ValueError(f"Missing or mismatched mask for {key}.")
                self.mask_paths[key] = paths
                digest.update((key + "\0" + ",".join(sha256_file(p) for p in paths) + "\n").encode())
            self.mask_content_sha256 = digest.hexdigest()

    def __len__(self):
        """返回清单图像数；训练每轮实际选取的样本由患者采样器决定。"""
        return len(self.rows)

    def __getitem__(self, index):
        """提供图像张量、[1]浮点标签与追踪标识；缺标签用-1占位供预测识别。"""
        row = self.rows[index]
        sample = dict(label=torch.tensor(float(row.get("label") or -1), dtype=torch.float32).reshape(1),
                    image_id=row["image_id"], patient_id=row["patient_id"],
                    image_path=row["image_path"])
        if self.mask_paths:
            sample["image"], sample["mask_coverage"] = self.transform(row["image_path"], self.mask_paths[row["image_id"]])
        else:
            sample["image"] = self.transform(row["image_path"])
        return sample


class PatientEpochSampler(Sampler):
    """每轮每名患者等机会抽一幅影像，不因患者拥有更多图像而增加其采样权重。"""

    def __init__(self, dataset: ManifestDataset, seed: int):
        """按核实的 patient_id 建立图像索引组，保存独立的采样种子。"""
        groups = defaultdict(list)
        for index, row in enumerate(dataset.rows):
            groups[row["patient_id"]].append(index)
        if "" in groups:
            raise ValueError("Patient sampling requires verified IDs.")
        self.groups, self.seed, self.epoch = dict(sorted(groups.items())), seed, 0

    def set_epoch(self, epoch: int):
        """让同一轮可复现、不同轮逐渐覆盖该患者的不同视图。"""
        self.epoch = epoch

    def __len__(self):
        """一轮样本数等于患者数，而非该训练清单的图像总数。"""
        return len(self.groups)

    def __iter__(self):
        """患者内均匀选图，再打乱患者顺序；不消耗模型初始化的随机流。"""
        rng = random.Random(self.seed + self.epoch)
        chosen = [rng.choice(images) for images in self.groups.values()]
        rng.shuffle(chosen)
        return iter(chosen)


def validate_manifests(datasets: dict[str, ManifestDataset], verify_pixels: bool = True) -> dict:
    """检查患者/路径/文件/解码像素跨集合重叠，并记录实际内容与清单指纹。"""
    owners = {kind: {} for kind in ("patient", "path", "file", "pixels")}
    summary = {}
    patient_labels = {}
    for split, dataset in datasets.items():
        patients = set()
        content = hashlib.sha256()
        for row in dataset.rows:
            patient = row["patient_id"]
            if not patient:
                raise ValueError(f"{split}: missing patient ID")
            if patient in patient_labels and patient_labels[patient] != row["label"]:
                raise ValueError(f"Patient {patient} has conflicting labels.")
            patient_labels[patient] = row["label"]
            patients.add(patient)
            # 同时检查元数据身份、文件内容和解码像素，不能仅按文件名判断数据独立性。
            keys = {"patient": patient, "path": str(Path(row["image_path"]).resolve()).casefold(),
                    "file": sha256_file(row["image_path"])}
            if verify_pixels:
                keys["pixels"] = decoded_hash(row["image_path"])
            if row.get("file_sha256") and row["file_sha256"] != keys["file"]:
                raise ValueError(f"Image content changed after manifest preparation: {row['image_id']}")
            if verify_pixels and row.get("pixel_sha256") and row["pixel_sha256"] != keys["pixels"]:
                raise ValueError(f"Decoded pixels changed after manifest preparation: {row['image_id']}")
            content.update((row["image_id"] + ":" + keys["file"] + "\n").encode())
            for kind, key in keys.items():
                previous = owners[kind].get(key)
                if previous is not None and previous != split:
                    raise ValueError(f"{kind} leakage across {previous}/{split}: {row['image_id']}")
                owners[kind][key] = split
        summary[split] = {"images": len(dataset), "patients": len(patients),
                          "manifest_sha256": sha256_file(dataset.manifest),
                          "image_content_sha256": content.hexdigest()}
    return summary


def training_statistics(rows: list[dict]) -> tuple[float, float]:
    """只从训练患者原图有效区域计算等患者权重的一、二阶矩，返回 mean/std。"""
    patients = defaultdict(list)
    for row in rows:
        image = read_grayscale(row["image_path"]).astype(np.float64)
        patients[row["patient_id"]].append((float(image.mean()), float(np.square(image).mean())))
    moments = np.array([np.mean(images, axis=0) for images in patients.values()])
    mean, second = moments.mean(axis=0)
    std = float(np.sqrt(max(0.0, second - mean * mean)))
    if std < 1e-6:
        raise ValueError("Training images have zero variance.")
    return float(mean), std


def prediction_content_fingerprint(rows: list[dict]) -> str:
    """将预测绑定到实际图像字节；也适用于没有患者编号的 BUSI 外部清单。"""
    digest = hashlib.sha256()
    for row in rows:
        actual = sha256_file(row["image_path"])
        if row.get("file_sha256") and actual != row["file_sha256"]:
            raise ValueError(f"Image content changed after manifest preparation: {row['image_id']}")
        if row.get("pixel_sha256") and decoded_hash(row["image_path"]) != row["pixel_sha256"]:
            raise ValueError(f"Decoded pixels changed after manifest preparation: {row['image_id']}")
        digest.update((row["image_id"] + ":" + actual + "\n").encode())
    return digest.hexdigest()
