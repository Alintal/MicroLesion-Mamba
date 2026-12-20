"""良恶性分类的指标与患者聚合规则，恶性始终为正类1。

供逐轮验证选模、训练后定阈值及最终测试复用；无定义的指标输出 None/null。
本文件只处理标签和预测，不执行模型前向或修改网络参数。
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(labels, probabilities, threshold: float = 0.5) -> dict:
    """由同一批真实标签/恶性概率计算排序指标与固定阈值指标，保留混淆计数。"""
    y, p = np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)
    if len(y) == 0 or y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Metrics require nonempty, aligned binary labels/probabilities.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not 0 <= threshold <= 1:
        raise ValueError("Probabilities and threshold must be finite and in [0,1].")
    pred = p >= threshold
    tp, tn = int(((y == 1) & pred).sum()), int(((y == 0) & ~pred).sum())
    fp, fn = int(((y == 0) & pred).sum()), int(((y == 1) & ~pred).sum())

    def ratio(a, b):
        """指标分母为零时明确返回 None，不把不可计算误写为0。"""
        return a / b if b else None

    sen, spe = ratio(tp, tp + fn), ratio(tn, tn + fp)
    both = len(np.unique(y)) == 2  # 单类子组不报告 AUROC 或 AP 的比较结论。
    pc = p.clip(1e-12, 1 - 1e-12)
    return dict(n=len(y), positives=int(y.sum()), negatives=int((y == 0).sum()), threshold=threshold,
                auroc=float(roc_auc_score(y, p)) if both else None,
                ap=float(average_precision_score(y, p)) if both else None,
                accuracy=(tp + tn) / len(y), sensitivity=sen, specificity=spe,
                ppv=ratio(tp, tp + fp), f1=ratio(2 * tp, 2 * tp + fp + fn),
                balanced_accuracy=(sen + spe) / 2 if sen is not None and spe is not None else None,
                cross_entropy=float(-(y * np.log(pc) + (1 - y) * np.log1p(-pc)).mean()),
                tp=tp, tn=tn, fp=fp, fn=fn)


def aggregate_patients(rows: list[dict]) -> list[dict]:
    """核对患者内标签一致性后平均影像概率；先平均概率，再由调用方应用阈值。"""
    groups = defaultdict(list)
    for row in rows:
        if not row.get("patient_id"):
            raise ValueError("Patient aggregation requires a verified nonempty patient_id.")
        groups[row["patient_id"]].append(row)
    result = []
    for patient, group in sorted(groups.items()):
        labels = {int(row["label"]) for row in group if str(row.get("label", "")) != ""}
        if len(labels) > 1:
            raise ValueError(f"Inconsistent labels for patient {patient}")
        result.append(dict(patient_id=patient, label=next(iter(labels)) if labels else "",
                           # BUS-BRA 在 Sigmoid 后按患者取各视图概率的算术平均，随后计算患者级指标。
                           probability=float(np.mean([float(row["probability"]) for row in group])),
                           n_images=len(group)))
    return result


def metrics_from_rows(rows: list[dict], threshold: float = 0.5) -> dict:
    """从统一预测表结构提取标签和概率；缺标签时拒绝计算评价指标。"""
    if any(str(row.get("label", "")) == "" for row in rows):
        raise ValueError("Metrics require labels for all rows; unlabeled images can still be predicted.")
    return binary_metrics([int(row["label"]) for row in rows],
                           [float(row["probability"]) for row in rows], threshold)


def select_youden_threshold(rows: list[dict]) -> float:
    """仅供验证集：最大化 J=SEN+SPE-1，并列取最小阈值。

    候选为观测到的不同概率以及0/1，类别规则固定为 p>=t 判恶性。
    """
    metrics_from_rows(rows)  # Validate labels and finite probabilities first.
    if len({int(row["label"]) for row in rows}) != 2:
        raise ValueError("Threshold selection requires both validation classes.")
    thresholds = sorted({0.0, 1.0, *(float(row["probability"]) for row in rows)})
    y = np.asarray([int(r["label"]) for r in rows])
    p = np.asarray([float(r["probability"]) for r in rows])
    scores = [((p[y == 1] >= t).mean() + (p[y == 0] < t).mean() - 1) for t in thresholds]
    maximum = max(scores)
    return next(t for t, score in zip(thresholds, scores) if abs(score - maximum) <= 1e-12)


def better_validation(candidate: dict, incumbent: dict | None) -> bool:
    """依次比较较高 AUROC、较低患者交叉熵；完全并列保留已保存的更早轮次。"""
    if candidate["auroc"] is None:
        raise ValueError("Validation AUROC is undefined; check the patient split.")
    if incumbent is None:
        return True
    # 不依据测试集分数或其他临时选择的指标更改此选模顺序。
    return (candidate["auroc"], -candidate["cross_entropy"]) > (
        incumbent["auroc"], -incumbent["cross_entropy"])


def paired_bootstrap_difference(base: list[dict], full: list[dict], repeats: int = 2000,
                                seed: int = 2027) -> dict:
    """在同一患者集合按类别分层、成对重采样，估计 full-base 的 AUROC 差值区间。"""
    if repeats < 1:
        raise ValueError("repeats must be positive.")
    a = {r["patient_id"]: r for r in base}
    b = {r["patient_id"]: r for r in full}
    if len(a) != len(base) or len(b) != len(full) or a.keys() != b.keys():
        raise ValueError("Paired bootstrap requires one row per matching patient.")
    ids = sorted(a)
    y = np.array([int(a[i]["label"]) for i in ids])
    if any(int(b[i]["label"]) != int(a[i]["label"]) for i in ids) or len(np.unique(y)) != 2:
        raise ValueError("Paired labels must match and include both classes.")
    pa = np.array([float(a[i]["probability"]) for i in ids])
    pb = np.array([float(b[i]["probability"]) for i in ids])
    rng, diffs = np.random.default_rng(seed), []
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    for _ in range(repeats):
        # 两模型共用同一份患者重采样索引，保持配对关系。
        index = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        diffs.append(roc_auc_score(y[index], pb[index]) - roc_auc_score(y[index], pa[index]))
    return dict(difference=float(roc_auc_score(y, pb) - roc_auc_score(y, pa)),
                ci95=[float(x) for x in np.quantile(diffs, [0.025, 0.975])], repeats=repeats, seed=seed)
