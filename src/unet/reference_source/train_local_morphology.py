"""用训练集掩膜拟合局部空间解码器及形态评分，锁定后在患者级评价。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import random
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from engine import seed_everything
from models.classifier import LesionMambaClassifier
from utils.checkpoint import initialize_from_a3, load_checkpoint, restore_model, save_checkpoint
from utils.io import read_json, sha256_file, write_csv, write_json
from utils.metrics import aggregate_patients, metrics_from_rows, paired_bootstrap_difference, select_youden_threshold


def load_cache(root,split,device):
    data=torch.load(root/(split+".pth"),map_location="cpu",weights_only=True)
    for key in ("fine","spatial_u","spatial_context","gray","valid","coverage"):
        if key in data:
            data[key]=data[key].to(device)
    return data


def inputs(data,ix):
    return [data[key][ix] for key in ("fine","spatial_u","spatial_context","gray")]


def horizontal(tokens):
    b,n,c=tokens.shape
    size=int(n**0.5)
    return tokens.reshape(b,size,size,c).flip(2).reshape_as(tokens)


def fit_decoder(module,data,seed):
    groups=defaultdict(list)
    for i,p in enumerate(data["ids"]):
        groups[p].append(i)
    rng=random.Random(seed)
    opt=torch.optim.AdamW(module.parameters(),lr=0.001,weight_decay=0.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=0.0001)
    history=[]
    for epoch in range(24):
        module.train()
        order=[rng.choice(groups[p]) for p in sorted(groups)]
        rng.shuffle(order)
        losses=[]
        for j in range(0,len(order),16):
            ix=order[j:j+16]
            fine,u,g,gray=inputs(data,ix)
            cover=data["coverage"][ix]
            if rng.random()<0.5:
                fine,u,g=map(horizontal,(fine,u,g))
                gray,cover=gray.flip(-1),cover.flip(-1)
            logits=module.locate(fine,u,g,gray)
            fg,bg=cover.split(1,dim=1)
            valid=fg+bg
            bce=(fg*F.softplus(-logits)+bg*F.softplus(logits)).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)
            q=logits.sigmoid()
            dice=(2*(fg*q).sum((1,2,3))+1)/((q*valid+fg).sum((1,2,3))+1)
            loss=(bce+1-dice).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite segmentation loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(),5)
            opt.step()
            losses.append(loss.detach().item())
        schedule.step()
        history.append(float(np.mean(losses)))
        if (epoch+1)%6==0:
            print("decoder",seed,epoch+1,round(history[-1],4),flush=True)
    return history


@torch.inference_mode()
def descriptors(module,data,include_target=False):
    pred,truth,dice=[],[],[]
    for start in range(0,len(data["ids"]),32):
        ix=slice(start,start+32)
        fine,u,g,gray=inputs(data,ix)
        q=module.locate(fine,u,g,gray).sigmoid()
        valid=data["valid"][ix]
        pred.append(module.describe(q,gray,valid).cpu())
        if include_target:
            fg=data["coverage"][ix,:1]
            truth.append(module.describe(fg,gray,valid).cpu())
            binary=(q>=0.5).float()
            dice.extend(((2*(binary*fg).sum((1,2,3))+1)/((binary*valid+fg).sum((1,2,3))+1)).cpu().tolist())
    return torch.cat(pred),torch.cat(truth) if truth else None,dice


def patients(data,logits):
    return aggregate_patients([dict(patient_id=p,label=int(y),probability=score) for p,y,score in
               zip(data["ids"],data["labels"].flatten().tolist(),logits.sigmoid().flatten().tolist())])


def score(module,data,desc):
    device=module.coefficient.device
    local=module.score(desc.to(device)).detach().cpu()
    return patients(data,data["base"]+0.5*local), patients(data,local)


def fit(args):
    digest=sha256_file(args.a3)
    ck=load_checkpoint(args.a3)
    train,val=[load_cache(args.cache,s,args.device) for s in ("train","val")]
    if set(train["ids"]) & set(val["ids"]) or {train["source_sha256"],val["source_sha256"]}!={digest}:
        raise ValueError("Unexpected data or source checkpoint.")
    base=patients(val,val["base"])
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    write_csv(args.out/"baseline.csv",base)
    for mode in args.modes:
        start=time.monotonic()
        seed_everything(args.seed)
        model=LesionMambaClassifier(dict(ck["config"]["model"],backend="torch",evidence_mode=mode))
        initialize_from_a3(model,ck["config"]["model"],ck["model_state_dict"])
        module=model.modules_by_stage["3"].local_evidence.to(args.device)
        history=fit_decoder(module,train,args.seed)
        predicted,marked,dice=descriptors(module.eval(),train,True)
        x=torch.cat([predicted,marked]).numpy()
        y=np.tile(train["labels"].numpy().ravel(),2)
        counts=Counter(train["ids"])
        weights=np.tile([0.5/counts[p] for p in train["ids"]],2)
        scaler=StandardScaler().fit(x,sample_weight=weights)
        lr=LogisticRegression(C=0.3,max_iter=1000,random_state=args.seed).fit(scaler.transform(x),y,sample_weight=weights)
        for dest,array in ((module.feature_mean,scaler.mean_),(module.feature_scale,scaler.scale_),
                           (module.coefficient,lr.coef_[0]),(module.intercept,lr.intercept_[0])):
            dest.copy_(torch.as_tensor(array,dtype=dest.dtype,device=dest.device))
        pred,alone=score(module,val,descriptors(module,val)[0])
        out=args.out/mode
        out.mkdir()
        threshold=select_youden_threshold(pred)
        write_csv(out/"validation.csv",pred)
        write_csv(out/"local_only.csv",alone)
        save_checkpoint(out/"classifier.pth",dict(kind="fixed_epoch",config={"model":asdict(model.config)},
            model_state_dict=model.cpu().state_dict(),preprocessing=ck["preprocessing"],
            label_map=ck["label_map"],data_fingerprints=ck["data_fingerprints"],source_sha256=digest,
            auxiliary_mask_sha256=train["mask_sha256"],training=dict(seed=args.seed,epochs=24,patients= len(counts),
            batch_size=16,scope="stage3.local_evidence",initial_lr=0.001,readout_C=0.3,local_logit_weight=0.5),threshold=threshold))
        stats=dict(seed=args.seed,mode=mode,checkpoint_sha256=sha256_file(out/"classifier.pth"),source_sha256=digest,
                   baseline=metrics_from_rows(base),metrics=metrics_from_rows(pred,threshold),
                   threshold=threshold,baseline_threshold=select_youden_threshold(base),local_only=metrics_from_rows(alone),
                   paired_auroc=paired_bootstrap_difference(base,pred),train_mean_dice=float(np.mean(dice)),
                   losses=history,seconds=round(time.monotonic()-start,2))
        write_json(out/"result.json",stats)
        print(mode,args.seed,stats["metrics"]["auroc"],stats["metrics"]["ap"],stats["seconds"],flush=True)


def heldout(args):
    data=load_cache(args.cache,"test",args.device)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    base=patients(data,data["base"])
    write_csv(args.out/"baseline.csv",base)
    for run in args.runs:
        original=read_json(run/"result.json")
        model,ck=restore_model(run/"classifier.pth",args.device,backend="torch")
        if ck["source_sha256"]!=data["source_sha256"] or sha256_file(run/"classifier.pth")!=original["checkpoint_sha256"]:
            raise ValueError("Locked checkpoint mismatch")
        module=model.modules_by_stage["3"].local_evidence
        pred,alone=score(module,data,descriptors(module,data)[0])
        key=f"{original['mode']}_{original['seed']}"
        write_csv(args.out/(key+".csv"),pred)
        write_json(args.out/(key+".json"),dict(seed=original["seed"],mode=original["mode"],checkpoint_sha256=original["checkpoint_sha256"],
                   threshold=original["threshold"],metrics=metrics_from_rows(pred,original["threshold"]),
                   baseline=metrics_from_rows(base,original["baseline_threshold"]),local_only=metrics_from_rows(alone),
                   paired_auroc=paired_bootstrap_difference(base,pred)))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["fit","heldout"])
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--a3",type=Path)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--modes",nargs="+",choices=["morph_dynamic","morph_static"],default=["morph_dynamic"])
    ap.add_argument("--runs",nargs="+",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(4)
    {"fit":fit,"heldout":heldout}[args.action](args)
