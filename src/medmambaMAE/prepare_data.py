"""真实数据准备入口：生成分类清单、患者划分及训练集归一化常量。

BUS-BRA 从核实的元数据读取患者号和标签，不从文件名猜患者身份。
BUSI 生成独立图像级外部清单，缺少可靠患者映射时患者号留空。
独立辅助清单保存 mask/占比；train.py 不把这些字段输入分类模型。
"""

from __future__ import annotations

import argparse, os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from datasets import decoded_hash, training_statistics
from utils.io import read_csv, sha256_file, write_csv, write_json


def _canonical_label(value: str) -> str:
    """明确映射良性0/恶性1；未定义的标签编码必须先核实，不自动猜测。"""
    value = value.strip().lower()
    mapping = {"0": "0", "1": "1", "benign": "0", "malignant": "1", "良性": "0", "恶性": "1"}
    if value not in mapping:
        raise ValueError(f"Unrecognized label {value!r}; map it explicitly to benign=0 / malignant=1.")
    return mapping[value]


def mask_occupancy(image_path: Path, masks: list[Path]) -> float | None:
    """掩膜取并集后计算原图相对占比；缺失或空掩膜返回 None，仅影响辅助分析。"""
    if not masks:
        return None
    with Image.open(image_path) as image:
        shape = (image.height, image.width)
    union = np.zeros(shape, dtype=bool)
    for mask in masks:
        with Image.open(mask) as image:
            array = np.asarray(image.convert("L"))
        if array.shape != shape:
            raise ValueError(f"Mask resolution does not match image: {mask}")
        union |= array > 0
    return float(union.mean()) if union.any() else None


def audit_rows(rows: list[dict], excluded_hashes: set[str] | None = None):
    """核查分类图像与精确重复：同标签保留固定代表，身份/标签冲突则停止。"""
    groups, kept, excluded = defaultdict(list), [], []
    for row in sorted(rows, key=lambda r: r["image_id"]):
        path = Path(row["image_path"])
        if "_mask" in path.stem.lower():
            raise ValueError(f"Classification image column points to a mask: {path}")
        row["file_sha256"] = sha256_file(path)
        row["pixel_sha256"] = decoded_hash(path)
        groups[row["pixel_sha256"]].append(row)
    errors = []
    for pixel_hash, group in groups.items():
        labels, patients = {r["label"] for r in group}, {r["patient_id"] for r in group if r["patient_id"]}
        if len(labels) > 1 or len(patients) > 1:
            errors.append([r["image_id"] for r in group])
            continue
        if excluded_hashes and pixel_hash in excluded_hashes:
            excluded.extend([{**r, "reason": "duplicate_of_development_data"} for r in group])
            continue
        kept.append(group[0])
        excluded.extend([{**r, "reason": "same_label_exact_pixel_duplicate"} for r in group[1:]])
    if errors:
        raise ValueError(f"Conflicting labels/patient IDs in exact-image groups; correct metadata first: {errors[:8]}")
    return kept, excluded


def prepare_patient_data(metadata, root, output_dir, image_column="image_path", patient_column="patient_id",
                         label_column="label", mask_column=None, seed=2026, size=256):
    """从病例元数据生成患者互斥的 train/val/test、训练统计量和数据审计记录。"""
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh data directory: {output}")
    root = Path(root).resolve()
    source = read_csv(metadata)
    if not source:
        raise ValueError("Empty metadata.")
    rows, auxiliary = [], {}
    ids = set()
    for record in source:
        for column in (image_column, patient_column, label_column):
            if column not in record or not record[column].strip():
                raise ValueError(f"Missing metadata column/value {column}")
        path = (root / record[image_column]).resolve()
        image_id = Path(record[image_column]).as_posix()
        if image_id in ids:
            raise ValueError(f"Repeated metadata image_id: {image_id}")
        ids.add(image_id)
        rows.append(dict(image_id=image_id, image_path=str(path), patient_id=record[patient_column].strip(),
                         label=_canonical_label(record[label_column])))
        if mask_column and record.get(mask_column):
            masks = [(root / p.strip()).resolve() for p in record[mask_column].split(";") if p.strip()]
            auxiliary[image_id] = dict(image_id=image_id, patient_id=record[patient_column].strip(), mask_paths=";".join(map(str, masks)),
                                       occupancy=mask_occupancy(path, masks))
    # 先核实患者与图像，再在患者表上分层划分，最后映射回该患者全部图像。
    rows, excluded = audit_rows(rows)
    patient_labels = {}
    for row in rows:
        patient = row["patient_id"]
        if patient in patient_labels and patient_labels[patient] != row["label"]:
            raise ValueError(f"Patient {patient} has multiple pathology labels; resolve before splitting.")
        patient_labels[patient] = row["label"]
    patients = sorted(patient_labels)
    labels = [patient_labels[p] for p in patients]
    # 先留出20%测试，再从余下80%中留出12.5%验证，约为70/10/20。
    development, test = train_test_split(patients, test_size=0.2, stratify=labels, random_state=seed)
    train, val = train_test_split(development, test_size=0.125,
                                  stratify=[patient_labels[p] for p in development], random_state=seed)
    manifests, split_stats = {}, {}
    for split, subset in (("train", train), ("val", val), ("test", test)):
        selected = [row for row in rows if row["patient_id"] in set(subset)]
        if len({r["label"] for r in selected}) != 2:
            raise ValueError(f"{split} has only one class; dataset too small for the requested split.")
        manifests[split] = selected
        write_csv(output / f"{split}.csv", [{**r,"image_path":Path(os.path.relpath(r["image_path"],output)).as_posix()} for r in selected])
        selected_aux = [auxiliary[r["image_id"]] for r in selected if r["image_id"] in auxiliary]
        if selected_aux:
            write_csv(output / f"{split}_auxiliary_masks.csv", selected_aux)
        split_stats[split] = dict(images=len(selected), patients=len(subset),
                                   malignant_patients=sum(patient_labels[p] == "1" for p in subset),
                                   malignant_images=sum(r["label"] == "1" for r in selected))
    # 统计量只读取训练图像，并用训练清单哈希绑定，验证/测试不得另算一套。
    mean, std = training_statistics(manifests["train"])
    write_json(output / "preprocessing.json", dict(preprocessing=dict(size=size, mean=mean, std=std,
               horizontal_flip=0.5, brightness=0.1, contrast=0.1),
               training_manifest_sha256=sha256_file(output / "train.csv"), statistics="patient_equal_original_valid_pixels"))
    if auxiliary:
        write_csv(output / "auxiliary_masks.csv", [auxiliary[r["image_id"]] for r in rows if r["image_id"] in auxiliary])
    if excluded:
        write_csv(output / "exclusions.csv", excluded)
    write_json(output / "audit.json", dict(source_metadata_sha256=sha256_file(metadata), split_seed=seed,
               splits=split_stats, excluded=len(excluded), patient_ids_inferred=False,
               note="Exact decoded grayscale duplicates checked. Near-duplicates require separate data review."))
    return output


def prepare_busi(root, output_dir, exclude_manifests=()):
    """清理原始 BUSI 的图像级外部清单；排除 normal、mask 及已知开发集重复图。"""
    output, root = Path(output_dir).resolve(), Path(root).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")
    forbidden = set()
    for manifest in exclude_manifests:
        for row in read_csv(manifest):
            path = Path(row["image_path"])
            path = path if path.is_absolute() else Path(manifest).resolve().parent / path
            forbidden.add(decoded_hash(path))
    rows, aux = [], {}
    for name, label in (("benign", "0"), ("malignant", "1")):
        directory = root / name
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
                continue
            if "_mask" in path.stem.lower():
                continue
            image_id = path.relative_to(root).as_posix()
            rows.append(dict(image_id=image_id, image_path=str(path.resolve()), label=label, patient_id=""))
            masks = sorted(path.parent.glob(path.stem + "_mask*" + path.suffix))
            aux[image_id] = dict(image_id=image_id, mask_paths=";".join(map(str, masks)),
                                 occupancy=mask_occupancy(path, masks))
    # 外部数据中无法核实的跨标签精确重复整组排除，完整记录排除原因。
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[decoded_hash(row["image_path"])].append(row)
    clean, conflicts = [], []
    for group in by_hash.values():
        if len({r["label"] for r in group}) > 1:
            conflicts.extend([{**r, "reason": "unresolved_cross_label_pixel_duplicate"} for r in group])
        else:
            clean.extend(group)
    kept, excluded = audit_rows(clean, forbidden)
    write_csv(output / "external.csv", kept)
    write_csv(output / "auxiliary_masks.csv", [aux[r["image_id"]] for r in kept])
    if excluded or conflicts:
        write_csv(output / "exclusions.csv", excluded + conflicts)
    write_json(output / "audit.json", dict(candidates=len(rows), included=len(kept),
               excluded=len(excluded) + len(conflicts), unit="deduplicated_image",
               patient_ids_available=False, checked_development_manifests=list(map(str, exclude_manifests)),
               note="Normal category excluded. No patient IDs fabricated from filenames. Near-duplicates still need review."))
    return output


def main():
    """按 --metadata 或 --busi-root 进入对应准备流程；import 时不会生成数据。"""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--metadata")
    source.add_argument("--busi-root")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-column", default="image_path")
    parser.add_argument("--patient-column", default="patient_id")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--mask-column")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--exclude-manifests", nargs="*", default=[])
    args = parser.parse_args()
    if args.busi_root:
        output = prepare_busi(args.busi_root, args.output_dir, args.exclude_manifests)
    else:
        output = prepare_patient_data(args.metadata, args.root, args.output_dir, args.image_column,
                                       args.patient_column, args.label_column, args.mask_column, args.seed, args.size)
    print(output)


if __name__ == "__main__":
    main()
