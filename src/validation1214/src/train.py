"""完整分类模型的监督训练总入口，负责把数据、模型、优化器和验证串起来。

调用：python train.py --config configs/full.json [--resume RUN/last.pth]
本文件创建 LesionMambaClassifier；每批前向/反向委托给 engine.train_epoch。
小试通过 --stop-after 1 在首轮结束，保留原 150 轮学习率调度。
"""

from __future__ import annotations

import argparse
import time
import json
import math
import os
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

# CUDA 确定性线性代数需要在首次使用 CUDA 运算前设置此变量。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.utils.data import DataLoader

from datasets import ManifestDataset, PatientEpochSampler, PreprocessConfig, validate_manifests
from engine import choose_device, parameter_groups, predict_rows, seed_everything, seed_worker, train_epoch
from models import LesionMambaClassifier
from models.selective_ssm import MambaMixer
from utils.checkpoint import capture_rng, load_checkpoint, restore_rng, save_checkpoint
from utils.config import TrainConfig, load_config
from utils.io import read_json, sha256_file, write_json
from utils.metrics import aggregate_patients, better_validation, metrics_from_rows


def code_identity() -> dict:
    """记录 Git 基础提交与核心源码哈希，将训练状态绑定到具体实现版本。"""
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    files = [*root.glob("*.py"), *root.glob("models/*.py"), *root.glob("utils/*.py")]
    return {"base_commit": commit, "source_sha256": {str(p.relative_to(root)): sha256_file(p) for p in sorted(files)}}


def fit(config_path: str, resume: str | None = None, stop_after: int | None = None) -> Path:
    """组织一次完整训练；stop_after 只供后续轮边界恢复校验，不修改既定调度预算。

    数据划分 -> 网络/优化器 -> 每轮训练与验证 -> best/last -> 验证定阈值。
    返回运行目录；不在本函数中依据测试集结果选模型或调整分类阈值。
    """
    # 1. 配置与随机性：所有模型按同一数据协议创建，已有运行目录不静默覆盖。
    cfg = load_config(config_path)
    tc = TrainConfig(**cfg["training"])
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive (epoch-boundary development run).")
    device = choose_device(tc.device)
    seed_everything(tc.seed, tc.deterministic)
    output = Path(cfg["output_dir"])
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError(f"Run directory already has files: {output}. Use a fresh output_dir or --resume.")
    output.mkdir(parents=True, exist_ok=True)
    # 2. 读取由训练患者统计得到的归一化常量，并检查三份清单之间的患者/像素泄漏。
    pre = read_json(cfg["data"]["preprocessing"])
    preprocessing = PreprocessConfig(**pre["preprocessing"])
    if preprocessing.size != cfg["model"]["input_size"]:
        raise ValueError("Preprocessing size must equal model input_size.")
    data = {split: ManifestDataset(cfg["data"][f"{split}_manifest"], preprocessing, training=split == "train")
            for split in ("train", "val", "test") if cfg["data"].get(f"{split}_manifest")}
    fingerprints = validate_manifests(data)
    if pre.get("training_manifest_sha256") != fingerprints["train"]["manifest_sha256"]:
        raise ValueError("Normalization statistics are not bound to this training manifest.")
    for split in ("train", "val"):
        if len({r["label"] for r in data[split].rows}) != 2:
            raise ValueError(f"{split} must contain both classes.")
    # 32像素仅用于小型工程校验：末端为1x1，训练 BatchNorm 不能遇到单样本批次。
    if cfg["model"]["input_size"] == 32 and (tc.batch_size == 1 or len(PatientEpochSampler(data["train"], tc.seed)) % tc.batch_size == 1):
        raise ValueError("32px development runs require training batches >=2 without a singleton tail.")
    # 每轮每名患者均匀抽一幅影像；验证则遍历该患者的全部合格影像再聚合概率。
    generator = torch.Generator().manual_seed(tc.seed)
    sampler = PatientEpochSampler(data["train"], tc.seed)
    common = dict(num_workers=tc.workers, pin_memory=device.type == "cuda", worker_init_fn=seed_worker,
                  generator=generator, persistent_workers=False)
    train_loader = DataLoader(data["train"], batch_size=tc.batch_size, sampler=sampler, **common)
    val_loader = DataLoader(data["val"], batch_size=tc.batch_size, shuffle=False, **common)
    # 3. 创建包含两处 mamba_block 的完整分类器，将所有应训练参数交给同一优化器。
    model = LesionMambaClassifier(cfg["model"]).to(device)
    groups, group_names = parameter_groups(model, tc.weight_decay)
    optimizer = torch.optim.AdamW(groups, lr=tc.learning_rate, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=tc.amp and device.type == "cuda")
    # 不同结构初始化消耗不同数量的随机数，因此单独重置后续增强随机流。
    # 若断点恢复，则以保存的随机状态覆盖此初始化状态。
    augmentation_seed = tc.seed + 100_000
    seed_everything(augmentation_seed, tc.deterministic)
    updates = math.ceil(len(train_loader) / tc.accumulation_steps)
    total_steps, warmup_steps = tc.epochs * updates, tc.warmup_epochs * updates
    start_epoch, global_step, best_metrics, best_epoch = 0, 0, None, -1
    identity = code_identity()
    if resume:
        # 续训必须恢复同一结构、同一数据与全部训练状态；best 不替代 last 的恢复职责。
        state = load_checkpoint(resume)
        if state.get("kind") != "last":
            raise ValueError("Resume requires last.pth with optimizer and RNG state.")
        # 数据内容仍逐项检查，目录可以随工程迁移。
        old = {**state["config"], "data": cfg["data"], "output_dir":cfg["output_dir"]}
        if old != cfg or state["data_fingerprints"] != fingerprints or state["preprocessing"] != asdict(preprocessing):
            raise ValueError("Resume config/data/preprocessing differ from the recorded run.")
        def sources(identity):
            return {k.replace(chr(92),"/"):v for k,v in identity["source_sha256"].items()}
        if sources(state["code_identity"]) != sources(identity):
            raise ValueError("Code changed since checkpoint; start a new run rather than claiming exact continuation.")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch, global_step = state["epoch"] + 1, state["scheduler_state"]["global_step"]
        best_metrics, best_epoch = state["best_metrics"], state["best_epoch"]
        generator.set_state(state["loader_rng_state"])
        restore_rng(state["rng_state"])
        if not (output / "best.pth").is_file():
            raise FileNotFoundError("Keep best.pth and last.pth together when resuming.")
    # 把实际设备、后端、参数分组与清单校验值一并归档，避免事后无法对应实验设置。
    environment = dict(python=platform.python_version(), torch=str(torch.__version__),
                       cuda=torch.version.cuda, device=str(device),
                       gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                       scan_backends=sorted({m.resolved_backend(device) for m in model.modules() if isinstance(m, MambaMixer)}),
                       trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       augmentation_seed=augmentation_seed)
    write_json(output / "config.json", cfg)
    write_json(output / "environment.json", {**environment, "code_identity": identity})
    write_json(output / "optimizer_groups.json", group_names)
    write_json(output / "data_audit.json", fingerprints)
    print(json.dumps(environment, ensure_ascii=False), flush=True)
    end_epoch = min(tc.epochs, stop_after) if stop_after is not None else tc.epochs
    for epoch in range(start_epoch, end_epoch):
        # 4. train_epoch 中的 model(images) 会经 classifier.forward 调用两处优化块。
        started = time.perf_counter()
        sampler.set_epoch(epoch)
        train_metrics, global_step = train_epoch(model, train_loader, optimizer, scaler, device,
                                                  tc, global_step, total_steps, warmup_steps)
        # 5. 验证使用同一网络的 eval 前向，不回传梯度；按患者平均后比较 AUROC。
        rows = predict_rows(model, val_loader, device, tc.amp)
        val_metrics = metrics_from_rows(aggregate_patients(rows))
        # 每轮先按患者平均图像概率，再以验证指标选 best；last 另存优化器等续训状态。
        improved = better_validation(val_metrics, best_metrics)
        if improved:
            best_metrics, best_epoch = val_metrics, epoch
        # state_dict 包括主干、Mamba、动态核、两级门控及分类头；不是只保存分类头。
        common_state = dict(model_state_dict=model.state_dict(), config=cfg, epoch=epoch,
                            preprocessing=asdict(preprocessing), label_map={"benign": 0, "malignant": 1},
                            data_fingerprints=fingerprints, code_identity=identity,
                            validation_metrics=val_metrics, best_metrics=best_metrics, best_epoch=best_epoch,
                            validation_reference=[{key: row[key] for key in ("image_id", "logit")} for row in rows])
        if improved:
            # 改善后立即序列化，避免只留内存引用、随后被下一轮参数更新覆盖。
            save_checkpoint(output / "best.pth", {**common_state, "kind": "best"})
        save_checkpoint(output / "last.pth", {**common_state, "kind": "last",
                        "optimizer_state_dict": optimizer.state_dict(), "scaler_state_dict": scaler.state_dict(),
                        "scheduler_state": {"global_step": global_step, "total_steps": total_steps, "warmup_steps": warmup_steps},
                        "loader_rng_state": generator.get_state(), "rng_state": capture_rng()})
        event = dict(seconds=time.perf_counter()-started, epoch=epoch, training=train_metrics, validation=val_metrics, selected=improved)
        with (output / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(event, ensure_ascii=False), flush=True)
    if end_epoch == tc.epochs:
        # 6. 训练完成后重新恢复 best；仅用验证集定阈值，生成固定的 inference.json。
        from evaluate import finalize_inference
        finalize_inference(output / "best.pth", output / "inference.json", device, cfg["data"]["val_manifest"])
    return output


def main():
    """解析命令行并调用 fit；被其他文件 import 时不会自动开始训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--stop-after", type=int, help="Development run: stop at this epoch boundary without changing the schedule.")
    args = parser.parse_args()
    fit(args.config, args.resume, args.stop_after)


if __name__ == "__main__":
    main()
