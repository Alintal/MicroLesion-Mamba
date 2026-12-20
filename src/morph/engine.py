"""批次级执行引擎：训练、验证和最终分类都调用同一个完整分类器。

train.py 调用 train_epoch 与 predict_rows；evaluate.py、predict.py 复用 predict_rows。
model(images) 自动进入 classifier.forward，再实际调用 mamba_block.forward。
"""

from __future__ import annotations

import math
import random
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


POSITION_LOSS_WEIGHT = 0.25


def position_supervision(aux, coverage):
    """两阶段平均，每幅图的前景和有效背景各占一半；补边不计入损失。"""
    terms = []
    for stage in aux.values():
        if "position_logits" not in stage:
            continue
        logits = stage["position_logits"].float()
        foreground, background = F.adaptive_avg_pool2d(coverage.float(), logits.shape[-2:]).split(1, dim=1)
        component_sums = torch.cat([(foreground * F.softplus(-logits)).sum((2, 3)),
                                    (background * F.softplus(logits)).sum((2, 3))], dim=1)
        mass = torch.cat([foreground.sum((2, 3)), background.sum((2, 3))], dim=1)
        terms.append(((component_sums / mass.clamp_min(1e-8)).sum(1) /
                      (mass > 0).sum(1).clamp_min(1)).mean())
    if not terms:
        raise ValueError("No spatial predictions for mask supervision.")
    return torch.stack(terms).mean()


def seed_everything(seed: int, deterministic: bool = True):
    """统一 Python、NumPy 与 PyTorch 随机流，设置所选确定性运算规则。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(_worker_id):
    """供 DataLoader 初始化各工作进程的 Python/NumPy 随机流。"""
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def choose_device(name: str) -> torch.device:
    """解析显式设备或 auto；要求 CUDA 却不可用时报告错误。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def parameter_groups(model: nn.Module, weight_decay: float):
    """覆盖全部应训练参数；偏置、归一化及 Mamba 标记参数不施加权重衰减。"""
    decay, no_decay, names = [], [], {"decay": [], "no_decay": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        exempt = parameter.ndim <= 1 or name.endswith(".bias") or getattr(parameter, "_no_weight_decay", False)
        group = "no_decay" if exempt else "decay"
        (no_decay if exempt else decay).append(parameter)
        names[group].append(name)
    if sum(p.numel() for p in decay + no_decay) != sum(p.numel() for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Optimizer parameter coverage mismatch.")
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}], names


def learning_rate_at_step(step: int, total_steps: int, warmup_steps: int, maximum: float, minimum: float) -> float:
    """按实际优化器更新步数进行线性预热与余弦衰减，供续训重建同一调度。"""
    if warmup_steps and step < warmup_steps:
        return maximum * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    return minimum + 0.5 * (maximum - minimum) * (1 + math.cos(math.pi * min(1.0, progress)))


def autocast_context(device, enabled):
    """仅在 CUDA 且开启 AMP 时使用 fp16；CPU 执行保持普通精度上下文。"""
    return torch.autocast(device_type="cuda", dtype=torch.float16) if enabled and device.type == "cuda" else nullcontext()


def train_epoch(model, loader, optimizer, scaler, device, cfg, global_step: int,
                total_steps: int, warmup_steps: int) -> tuple[dict, int]:
    """训练一轮：影像 -> 完整网络 logit -> BCE -> 自动反向 -> 所有模块联合更新。

    不直接调用某个 mamba_block.backward；自动微分沿完整计算图逐层回传。
    返回本轮日志与实际全局更新步数；支持最后不足一个完整组的梯度累积。
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss, total_samples, gradient_norms, overflow_skips = 0.0, 0, [], 0
    accumulation = cfg.accumulation_steps
    group_samples = 0
    for index, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        # 标签只用于分类损失，不作为 Mamba 或动态核生成器的输入。
        with autocast_context(device, cfg.amp):
            if "mask_coverage" in batch:
                logits, aux = model(images, return_aux=True)
                position_loss = position_supervision(aux, batch["mask_coverage"].to(device))
            else:
                logits = model(images)
            if logits.shape != labels.shape:
                raise ValueError(f"BCE shape mismatch: {logits.shape} != {labels.shape}")
            loss_sum = criterion(logits, labels)
            if "mask_coverage" in batch:
                loss_sum = loss_sum + labels.shape[0] * POSITION_LOSS_WEIGHT * position_loss
                if "local_score" in aux.get("stage3", {}):
                    loss_sum = loss_sum + 0.5 * criterion(aux["stage3"]["local_score"], labels)
        if not torch.isfinite(loss_sum):
            raise FloatingPointError("Non-finite classification loss.")
        # g/alpha/beta 的生成器、基础核、两路 Mamba 及主干均保持在此计算图中。
        scaler.scale(loss_sum).backward()
        n = labels.shape[0]
        group_samples += n
        total_samples += n
        total_loss += loss_sum.detach().item()
        if (index + 1) % accumulation == 0 or index + 1 == len(loader):
            # 先解除 AMP 梯度缩放，再按本组实际样本数平均，最后执行梯度裁剪。
            scaler.unscale_(optimizer)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(group_samples)
            norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=False)
            if not torch.isfinite(norm):
                if not scaler.is_enabled():
                    raise FloatingPointError("Non-finite FP32 gradients.")
                # AMP 溢出时跳过本次更新并降低缩放尺度；不推进学习率步数。
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                group_samples = 0
                overflow_skips += 1
                continue
            lr = learning_rate_at_step(global_step, total_steps, warmup_steps,
                                       cfg.learning_rate, cfg.min_learning_rate)
            for group in optimizer.param_groups:
                group["lr"] = lr
            scaler.step(optimizer)  # 真正更新网络参数；门控值本身在下次前向重新计算。
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            group_samples = 0
            global_step += 1
            gradient_norms.append(float(norm))
    if not total_samples:
        raise ValueError("No training samples.")
    return dict(loss=total_loss / total_samples, samples=total_samples,
                learning_rate=optimizer.param_groups[0]["lr"],
                mean_gradient_norm=float(np.mean(gradient_norms)) if gradient_norms else None,
                updates=len(gradient_norms), amp_overflow_skips=overflow_skips), global_step


@torch.inference_mode()
def predict_rows(model, loader, device, amp: bool = False) -> list[dict]:
    """同一模型的无梯度分类前向，返回逐图像 logit/恶性概率，不在此选择阈值。

    eval 固定 BatchNorm 等层的运行行为，inference_mode 关闭梯度记录；
    Mamba 与动态门控仍执行计算，不因进入评估模式而被绕过。
    """
    model.eval()
    rows = []
    for batch in loader:
        with autocast_context(device, amp):
            logits = model(batch["image"].to(device, non_blocking=True)).float().reshape(-1)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite prediction.")
        probabilities = logits.sigmoid().cpu().tolist()  # 训练损失前不加 sigmoid，预测时才显式转概率。
        logits = logits.cpu().tolist()
        for index, (logit, probability) in enumerate(zip(logits, probabilities)):
            label = int(batch["label"][index].item())
            rows.append(dict(image_id=batch["image_id"][index], patient_id=batch["patient_id"][index],
                             image_path=batch["image_path"][index], label=label if label >= 0 else "",
                             logit=logit, probability=probability))
    return rows
