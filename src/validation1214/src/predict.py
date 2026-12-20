"""最终分类入口：加载已固定的完整模型与阈值，输出良恶性概率、类别和统计。

本文件不训练参数，也不按输入清单的分类效果修改模型或阈值。
没有真实标签的清单仍可分类；只有评价指标的计算需要标签。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from datasets import ManifestDataset, PreprocessConfig, prediction_content_fingerprint
from engine import choose_device, predict_rows
from utils.checkpoint import restore_model
from utils.io import read_json, sha256_file, write_csv, write_json
from utils.metrics import aggregate_patients, metrics_from_rows


def predict_manifest(inference_path, manifest, output_dir, unit="patient", device="auto", batch_size=2,
                     plots=False, backend=None, expected_model=None, expected_repeat=None) -> dict:
    """inference.json + 图像清单 -> 完整模型前向 -> 逐图像/患者预测文件。

    unit=patient 用于有核实患者编号的 BUS-BRA，unit=image 用于 BUSI 图像级补充测试。
    backend 可切换等方程扫描求值器；不更换分类模型结构或权重。
    """
    if batch_size < 1 or unit not in {"image", "patient"}:
        raise ValueError("batch_size must be positive; unit must be image or patient.")
    inference = read_json(inference_path)
    if inference.get("format_version") != 1:
        raise ValueError("Unsupported inference configuration.")
    checkpoint = Path(inference["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = Path(inference_path).resolve().parent / checkpoint
    if sha256_file(checkpoint) != inference["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash does not match the frozen inference configuration.")
    # 1. 先核对检查点哈希，再由同一网络定义严格恢复完整参数。
    device = choose_device(device)
    model, state = restore_model(checkpoint, device, backend)
    if state.get("kind") != "best":
        raise ValueError("Frozen classification requires the validation-selected best checkpoint.")
    if inference["preprocessing"] != state["preprocessing"] or inference["label_map"] != state["label_map"]:
        raise ValueError("Inference preprocessing/class mapping differs from the saved classifier.")
    if expected_model:
        import ast
        tree=ast.parse(Path(__file__).with_name("pilot.py").read_text("utf8"))
        groups=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","")=="GROUPS"))
        cfg=state["config"]["model"]
        stages,fusion,op=groups[expected_model]
        if list(cfg["stages"])!=stages or cfg["fusion"]!=fusion or cfg["sequence_op"]!=op:
            raise ValueError("Checkpoint architecture does not match selected model.")
    if expected_repeat and state["config"]["training"]["seed"]!={"1":17,"2":7,"3":27}[expected_repeat]:
        raise ValueError("Checkpoint does not match selected repeat.")
    threshold = float(inference["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Frozen threshold must be in [0,1].")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Prediction output directory is not empty: {output}")
    # 2. 使用训练时保存的预处理；不根据新测试数据重估均值和标准差。
    dataset = ManifestDataset(manifest, PreprocessConfig(**state["preprocessing"]), require_labels=False)
    image_content_sha256 = prediction_content_fingerprint(dataset.rows)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    # 3. predict_rows -> model(images) -> classifier -> mamba_block，最终仍由优化网络分类。
    rows = predict_rows(model, loader, device, bool(inference["amp"] and device.type == "cuda"))
    for row in rows:
        row.update(predicted_label=int(row["probability"] >= threshold), threshold=threshold,
                   seed=inference["seed"], checkpoint_sha256=inference["checkpoint_sha256"])
    write_csv(output / "image_predictions.csv", rows)
    # 4. 对每图概率应用冻结阈值；患者级先平均概率，再对平均值应用同一阈值。
    evaluation_rows = aggregate_patients(rows) if unit == "patient" else rows
    if unit == "patient":
        for row in evaluation_rows:
            row.update(predicted_label=int(row["probability"] >= threshold), threshold=threshold,
                       checkpoint_sha256=inference["checkpoint_sha256"])
        write_csv(output / "patient_predictions.csv", evaluation_rows)
    # 5. 评价与分类分开：缺标签时仍保存概率/类别，仅把指标标为不可计算。
    labeled = all(str(row["label"]) != "" for row in evaluation_rows)
    result = dict(unit=unit, device=str(device), configured_scan_backend=model.config.backend,
                  image_content_sha256=image_content_sha256,
                  manifest_sha256=sha256_file(manifest), inference_sha256=sha256_file(inference_path),
                  checkpoint_sha256=inference["checkpoint_sha256"], n=len(evaluation_rows), threshold=threshold,
                  metrics=metrics_from_rows(evaluation_rows, threshold) if labeled else None,
                  metrics_at_05=metrics_from_rows(evaluation_rows, 0.5) if labeled else None)
    write_json(output / "metrics.json", result)
    if plots and labeled:
        from utils.plots import plot_predictions
        plot_predictions(evaluation_rows, output, threshold)
    return result


def main():
    """解析正式预测的清单、评价单位、输出目录和可选绘图参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--unit", choices=["patient", "image"], default="patient")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--backend", choices=["auto", "torch", "cuda", "sequential"],
                        help="Optional evaluator override, e.g. --device cpu --backend torch. Weights are unchanged.")
    parser.add_argument("--expected-model")
    parser.add_argument("--expected-repeat")
    args = parser.parse_args()
    info = predict_manifest(args.inference, args.manifest, args.output_dir, args.unit,
                             args.device, args.batch_size, args.plots, args.backend, args.expected_model, args.expected_repeat)
    print(info)


if __name__ == "__main__":
    main()
