"""全工程共享的 CSV/JSON 与哈希读写，不依赖模型或训练循环。"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    """分块计算文件指纹，供数据清单、检查点和代码版本关联使用。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: str | Path) -> list[dict]:
    """读取含可选 UTF-8 BOM 的清单/预测表，保留字段字符串供调用方明确转换。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict]):
    """写出统一字段的 CSV；拒绝用空文件冒充有效清单或预测结果。"""
    if not rows:
        raise ValueError("Refusing to write an empty prediction/manifest file.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, value):
    """先写临时文件后原子替换；禁止 NaN，无法计算的指标应明确使用 None/null。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name, suffix=".tmp", delete=False) as f:
        temporary = f.name
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(temporary, path)


def read_json(path: str | Path):
    """统一读取配置、预处理与推理记录。"""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
