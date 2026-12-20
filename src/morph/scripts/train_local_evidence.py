"""冻结正式 A3，缓存其空间序列后按患者训练局部证据分支。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from datasets import ManifestDataset, PreprocessConfig, validate_manifests
from engine import position_supervision, seed_everything
from models.classifier import LesionMambaClassifier
from utils.checkpoint import initialize_from_a3, load_checkpoint, restore_model, save_checkpoint
from utils.io import read_json, sha256_file, write_csv, write_json
from utils.metrics import aggregate_patients, metrics_from_rows, paired_bootstrap_difference, select_youden_threshold


@torch.inference_mode()
def cache(args):
    target = args.cache / (args.split + ".pth")
    if target.exists():
        raise FileExistsError(target)
    device = torch.device(args.device)
    model, ck = restore_model(args.a3, device, backend="torch")
    if model.config.fusion != "gated" or model.config.local_mode != "none" or model.config.evidence_mode != "none":
        raise ValueError("Expected a plain A3 backbone.")
    mask_file = args.manifests / "train_auxiliary_masks.csv" if args.split == "train" else None
    data = ManifestDataset(args.manifests/(args.split+".csv"), PreprocessConfig(**ck["preprocessing"]), mask_manifest=mask_file)
    audit = validate_manifests({args.split:data})[args.split]
    if audit["image_content_sha256"] != ck["data_fingerprints"][args.split]["image_content_sha256"]:
        raise ValueError("Image/label fingerprints differ from A3.")
    values = defaultdict(list)
    labels, ids, image_ids = [], [], []
    size = model.modules_by_stage["3"].height
    for batch in DataLoader(data, batch_size=4, shuffle=False):
        logits, aux = model(batch["image"].to(device), return_aux=True)
        stage = aux["stage3"]
        for name in ("spatial_u", "spatial_context"):
            values[name].append(stage[name].cpu().float())
        if args.multiscale:
            values["fine"].append(aux["stage2"]["spatial_u"].cpu().float())
            values["gray"].append(F.avg_pool2d(batch["image"][:, :1], 4))
            # 补边等于归一化后的精确零，用行列支持恢复有效矩形。
            nz = batch["image"][:, :1] != 0
            valid = nz.any(-1,keepdim=True) & nz.any(-2,keepdim=True)
            values["valid"].append(F.avg_pool2d(valid.float(),4))
        values["base"].append(logits.cpu().float())
        if mask_file:
            target_size = size * 4 if args.multiscale else size
            values["coverage"].append(F.adaptive_avg_pool2d(batch["mask_coverage"], (target_size,target_size)))
        labels.extend(batch["label"].flatten().tolist())
        ids.extend(batch["patient_id"])
        image_ids.extend(batch["image_id"])
    payload = {key:torch.cat(parts) for key,parts in values.items()}
    payload.update(labels=torch.tensor(labels).reshape(-1,1), ids=ids, image_ids=image_ids,
                   source_sha256=sha256_file(args.a3), fingerprint=audit, mask_sha256=data.mask_content_sha256)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    torch.save(payload, partial)
    partial.replace(target)
    print(args.split, len(labels), "images", len(set(ids)), "patients", flush=True)


@torch.inference_mode()
def predict(expert, data, device):
    output = []
    for start in range(0,len(data["ids"]),32):
        ix = slice(start,start+32)
        z = data["base"][ix].to(device)
        if expert is not None:
            delta, _ = expert(data["spatial_u"][ix].to(device), data["spatial_context"][ix].to(device))
            z = z + 0.5 * delta
        for j,p in enumerate(z.sigmoid().flatten().cpu().tolist(),start):
            output.append(dict(image_id=data["image_ids"][j], patient_id=data["ids"][j],
                               label=int(data["labels"][j].item()),probability=p))
    return aggregate_patients(output)


def fit(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    device = torch.device(args.device)
    ck = load_checkpoint(args.a3)
    digest = sha256_file(args.a3)
    train, val = [torch.load(args.cache/(s+".pth"), map_location="cpu", weights_only=True) for s in ("train","val")]
    if train["source_sha256"] != digest or val["source_sha256"] != digest or set(train["ids"]) & set(val["ids"]):
        raise ValueError("Source weight or patient-split mismatch.")
    by_patient = defaultdict(list)
    for i,p in enumerate(train["ids"]):
        by_patient[p].append(i)
    # 每轮每位患者均匀选一幅，匹配三种结构的数据顺序和初值。
    args.out.mkdir(parents=True)
    baseline = predict(None,val,device)
    write_csv(args.out/"baseline.csv",baseline)
    for mode in args.modes:
        start = time.monotonic()
        seed_everything(args.seed, True)
        rng = random.Random(args.seed)
        cfg = dict(ck["config"]["model"], evidence_mode=mode, backend="torch")
        model = LesionMambaClassifier(cfg)
        initialize_from_a3(model, ck["config"]["model"], ck["model_state_dict"])
        expert = model.modules_by_stage["3"].local_evidence.to(device)
        opt = torch.optim.AdamW(expert.parameters(), lr=0.001, weight_decay=0.001)
        history = []
        for epoch in range(12):
            expert.train()
            order = [rng.choice(by_patient[p]) for p in sorted(by_patient)]
            rng.shuffle(order)
            losses = []
            for offset in range(0,len(order),32):
                ix = order[offset:offset+32]
                u,g,z,y,coverage = [train[k][ix].to(device) for k in ("spatial_u","spatial_context","base","labels","coverage")]
                local, position = expert(u,g)
                loss = (F.binary_cross_entropy_with_logits(z+0.5*local,y)
                        + 0.5 * F.binary_cross_entropy_with_logits(local,y)
                        + 0.25 * position_supervision({"stage3":{"position_logits":position}},coverage))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Invalid local evidence loss.")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(expert.parameters(), 5.0)
                opt.step()
                losses.append(loss.detach().item())
            history.append(sum(losses)/len(losses))
        pred = predict(expert.eval(),val,device)
        out = args.out / mode
        out.mkdir()
        write_csv(out/"validation.csv",pred)
        t = select_youden_threshold(pred)
        stats = dict(seed=args.seed, mode=mode, source_sha256=digest, train_patients=len(by_patient),
                     train_images=len(train["ids"]), seen_patients_per_epoch=len(order), epochs=12,
                     losses=history, mask_sha256=train["mask_sha256"], threshold=t,
                     baseline_threshold=select_youden_threshold(baseline), baseline=metrics_from_rows(baseline),
                     metrics=metrics_from_rows(pred,t), paired_auroc=paired_bootstrap_difference(baseline,pred,2000,2027),
                     seconds=round(time.monotonic()-start,2))
        save_checkpoint(out/"classifier.pth",dict(kind="fixed_epoch",config={"model":asdict(model.config)},
            model_state_dict=model.cpu().state_dict(),preprocessing=ck["preprocessing"], label_map=ck["label_map"],
            data_fingerprints=ck["data_fingerprints"],source_sha256=digest, auxiliary_mask_sha256=train["mask_sha256"],
            training=dict(seed=args.seed,epochs=12,batch_size=32,scope="stage3.local_evidence",
                          learning_rate=0.001, weight_decay=0.001),threshold=t))
        stats["checkpoint_sha256"]=sha256_file(out/"classifier.pth")
        write_json(out/"result.json",stats)
        print(mode, args.seed, stats["metrics"]["auroc"],stats["metrics"]["ap"],stats["seconds"], flush=True)


def heldout(args):
    data = torch.load(args.cache/"test.pth", map_location="cpu", weights_only=True)
    dev = torch.device(args.device)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    baseline = predict(None,data,dev)
    write_csv(args.out/"baseline.csv",baseline)
    for folder in args.runs:
        r = read_json(folder/"result.json")
        model, ck = restore_model(folder/"classifier.pth",dev,backend="torch")
        if sha256_file(folder/"classifier.pth") != r["checkpoint_sha256"] or data["source_sha256"] != ck["source_sha256"]:
            raise ValueError("Locked checkpoint mismatch.")
        predictions = predict(model.modules_by_stage["3"].local_evidence,data,dev)
        key = f"{r['mode']}_{r['seed']}"
        write_csv(args.out/(key+".csv"),predictions)
        write_json(args.out/(key+".json"),dict(mode=r["mode"],seed=r["seed"],checkpoint_sha256=r["checkpoint_sha256"],
                   threshold=r["threshold"],metrics=metrics_from_rows(predictions,r["threshold"]),
                   baseline=metrics_from_rows(baseline,r["baseline_threshold"]),
                   paired_auroc=paired_bootstrap_difference(baseline,predictions)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["cache","fit","heldout"])
    parser.add_argument("--a3",type=Path)
    parser.add_argument("--manifests",type=Path)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--split",choices=["train","val","test"])
    parser.add_argument("--multiscale",action="store_true")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--modes",nargs="+",choices=["dynamic","uniform","static"],default=["dynamic","uniform","static"])
    parser.add_argument("--runs",nargs="+",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    {"cache":cache,"fit":fit,"heldout":heldout}[args.action](args)
