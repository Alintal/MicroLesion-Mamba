"""训练后的验证复核与阈值固定入口；逐轮验证本身位于 train.py + engine.py。

恢复完整 best 模型 -> 验证 logit 一致性 -> 患者概率聚合 -> 选阈值 -> inference.json。
本文件只使用验证集，不用测试结果选择分类阈值。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from datasets import ManifestDataset, PreprocessConfig, validate_manifests
from engine import choose_device, predict_rows
from utils.checkpoint import restore_model
from utils.io import sha256_file, write_csv, write_json
from utils.metrics import aggregate_patients, metrics_from_rows, select_youden_threshold


def finalize_inference(checkpoint_path, output_path, device="cpu", validation=None) -> dict:
    """将验证选中的完整模型和验证阈值绑定为最终分类配置，返回该配置字典。"""
    device = choose_device(str(device))
    checkpoint_path, output_path = Path(checkpoint_path).resolve(), Path(output_path).resolve()
    # restore_model 会重新建立 classifier，其中包括两处 mamba_block，并严格载入全部状态。
    model, state = restore_model(checkpoint_path, device)
    if state.get("kind") != "best":
        raise ValueError("Final inference configuration must be based on validation-selected best.pth.")
    val_path = validation or state["config"]["data"]["val_manifest"]
    if sha256_file(val_path) != state["data_fingerprints"]["val"]["manifest_sha256"]:
        raise ValueError("Validation manifest changed after training.")
    dataset = ManifestDataset(val_path, PreprocessConfig(**state["preprocessing"]))
    current = validate_manifests({"val": dataset})["val"]
    if current != state["data_fingerprints"]["val"]:
        raise ValueError("Validation image content changed after training.")
    loader = DataLoader(dataset, batch_size=state["config"]["training"]["batch_size"], shuffle=False, num_workers=0)
    amp = bool(state["config"]["training"]["amp"] and device.type == "cuda")
    rows = predict_rows(model, loader, device, amp)
    # 复核保存前后的同序验证输出，检查恢复的是否确为参与选模的同一分类器。
    reference = state["validation_reference"]
    if [r["image_id"] for r in reference] != [r["image_id"] for r in rows]:
        raise ValueError("Reload verification: validation order changed.")
    maximum = float(np.max(np.abs(np.array([r["logit"] for r in reference]) - np.array([r["logit"] for r in rows]))))
    if not np.allclose([r["logit"] for r in reference], [r["logit"] for r in rows],
                       atol=5e-3 if state["config"]["training"]["amp"] else 1e-5, rtol=1e-4):
        raise RuntimeError(f"Reloaded classifier differs from saved validation logits (max error {maximum}).")
    patients = aggregate_patients(rows)
    # 主任务按患者定阈值；测试及外部 BUSI 沿用此阈值，不重新搜索。
    threshold = select_youden_threshold(patients)
    inference = dict(format_version=1, checkpoint=checkpoint_path.name if checkpoint_path.parent==output_path.parent else str(checkpoint_path), checkpoint_sha256=sha256_file(checkpoint_path),
                     threshold=threshold, threshold_rule="validation_patient_Youden_smallest_tie_p_ge_t",
                     label_map=state["label_map"], preprocessing=state["preprocessing"],
                     aggregation="patient_arithmetic_mean_probability", amp=amp,
                     seed=state["config"]["training"]["seed"], best_epoch=state["epoch"],
                     validation_manifest_sha256=sha256_file(val_path),
                     validation_metrics=metrics_from_rows(patients, threshold),
                     validation_metrics_at_05=metrics_from_rows(patients, 0.5),
                     reload_max_logit_error=maximum)
    write_csv(output_path.parent / "validation_images.csv", rows)
    write_csv(output_path.parent / "validation_patients.csv", patients)
    write_json(output_path, inference)
    return inference


def main():
    """支持训练结束自动调用，也支持以后单独恢复 best 后执行验证定阈值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--validation")
    args = parser.parse_args()
    info = finalize_inference(args.checkpoint, args.output, args.device, args.validation)
    print(f"Frozen threshold={info['threshold']:.6f}; reload logit error={info['reload_max_logit_error']:.3g}")


if __name__ == "__main__":
    main()
