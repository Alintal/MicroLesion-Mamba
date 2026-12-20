"""U-Net 双创新迁移实验的第二阶段。冻结新训练的门控主干，拟合定位器并对照两种局部评分。"""
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from torch.utils.data import DataLoader

from network import EncoderClassifier

JOB = Path(__file__).resolve().parent
ROOT = JOB.parent
sys.path.insert(0, str(JOB / "reference_source"))
import readout as cnn
sys.path.insert(0, str(cnn.MORPH / "scripts"))
from train_local_morphology import fit_decoder
from datasets import ManifestDataset, PreprocessConfig
from engine import seed_everything
from models.local_morphology import LocalMorphology, image_fields
from utils.io import read_csv, read_json, sha256_file, write_csv, write_json
from utils.metrics import aggregate_patients, metrics_from_rows, paired_bootstrap_difference, select_youden_threshold

MAN = ROOT / "medmambaMAE/data/busbra"
OUT = JOB / "local"
SEED = 27


def dataset(split, prep, masks=False):
    manifest = MAN.parent / "busi/external.csv" if split == "external" else MAN / (split + ".csv")
    return ManifestDataset(manifest, prep, mask_manifest=MAN/(split + "_auxiliary_masks.csv") if masks else None)


@torch.no_grad()
def cache(encoder, ds, use_masks, plain=None):
    """以相同图像顺序缓存整图 logit 和第四章的三路空间表示。人工掩膜只在拟合时加入缓存。"""
    columns = defaultdict(list)
    ids, images = [], []
    for batch in DataLoader(ds, batch_size=2):
        x = batch["image"].cuda()
        base, fine, coarse, context = encoder.local_inputs(x)
        if plain is not None:
            columns["plain"].append(plain(x).cpu())
        gray, valid = image_fields(x)
        for key, value in zip(("fine", "spatial_u", "spatial_context"), (fine, coarse, context)):
            columns[key].append(value.cpu())
        columns["gray"].append(gray.cpu())
        columns["valid"].append((valid > .5).float().cpu())
        columns["base"].append(base.cpu())
        columns["y"].append(batch["label"])
        if use_masks:
            columns["coverage"].append(F.avg_pool2d(batch["mask_coverage"], 4))
        images.extend(batch["image_id"])
        ids.extend(batch["patient_id"])
    return dict(ids=ids, images=images, **{k: torch.cat(v) for k, v in columns.items()})


def localization_inputs(d, ix):
    """细网格来自 E4；粗网格与路由上下文来自 E5；灰度使用同一预处理影像。"""
    return [d[k][ix].cuda() for k in ("fine", "spatial_u", "spatial_context", "gray")]


def train_decoder(d):
    """仅用训练掩膜监督第四章定位器。冻结特征不带计算图，不更新编码器的参数或 BN。"""
    seed_everything(SEED)
    decoder = LocalMorphology(128, 256, dynamic=True).cuda()
    keys = ("fine", "spatial_u", "spatial_context", "gray", "coverage")
    train_inputs = {key: d[key].cuda() for key in keys}
    train_inputs["ids"] = d["ids"]
    losses = fit_decoder(decoder, train_inputs, SEED)
    write_csv(OUT/"decoder_history.csv", [dict(epoch=i, loss=v) for i, v in enumerate(losses, 1)])
    torch.save(decoder.state_dict(), OUT/"decoder.pth")
    return decoder.eval()


@torch.no_grad()
def readout_inputs(decoder, d, training=False):
    """一次定位同时产生两种局部评分头的输入，避免因两次定位预测不同而混淆比较。"""
    columns = defaultdict(list)
    for start in range(0, len(d["ids"]), 16):
        ix = slice(start, start+16)
        gray, valid = d["gray"][ix].cuda(), d["valid"][ix].cuda()
        # locate 用粗网格上下文产生四项选核权重，在细网格上残差滤波；双尺度特征
        # 与灰度对齐后产生 S。Q=sigmoid(S) 经同一后处理得到病灶掩膜 M。
        prob = decoder.locate(*localization_inputs(d, ix)).sigmoid()
        pairs = [("x", "descriptors", prob)]
        if training:
            pairs.append(("target", "marked", d["coverage"][ix,:1].cuda()))
        for name, desc_name, q in pairs:
            mask = cnn.region(q, valid)
            desc = LocalMorphology.describe(q, gray, valid)
            torch.testing.assert_close(desc[:,0], mask.sum((1,2,3))/valid.sum((1,2,3)))
            columns[name].append(torch.cat((gray,mask,valid),1))
            columns[desc_name].append(desc.cpu())
    return {**{k:d[k] for k in ("images","ids","base","y","plain") if k in d}, **{k:torch.cat(v) for k,v in columns.items()}}


def fit_lr(d):
    """仅在训练集用预测区域与标注区域拟合标准化器和逻辑回归，每名患者总权重为一。"""
    x = torch.cat([d["descriptors"], d["marked"]]).numpy()
    y = np.tile(d["y"].numpy().ravel(),2)
    counts = Counter(d["ids"])
    weights = np.tile([.5/counts[p] for p in d["ids"]],2)
    scaler = StandardScaler().fit(x,sample_weight=weights)
    lr = LogisticRegression(C=.3,max_iter=1000,random_state=SEED).fit(scaler.transform(x),y,sample_weight=weights)
    result = dict(names=LocalMorphology.names, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                  coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]), fusion=.5)
    write_json(OUT/"regression.json",result)
    return result


def evaluate(split, d, lr, head, thresholds):
    """14 项的标准化贡献加截距得到 z_L；两种局部头均用相同的 z_A 和系数 0.5。"""
    desc = d["descriptors"].double()
    tensor = lambda key: torch.tensor(lr[key],dtype=torch.float64)
    contributions = (desc-tensor("mean")) / tensor("scale") * tensor("coef")
    local = contributions.sum(1,keepdim=True)+lr["intercept"]
    logits = {"plain":d["plain"], "U-A":d["base"], "U-B":d["base"]+.5*local, "U-C":d["base"]+.5*cnn.infer(head,d["x"])}
    scores, images, patients = {}, {}, {}
    for tag,z in logits.items():
        rows = [dict(image_id=i,patient_id=p,label=int(y),probability=prob,logit=val) for i,p,y,prob,val in
                zip(d["images"],d["ids"],d["y"].flatten(),z.sigmoid().flatten().tolist(),z.flatten().tolist())]
        write_csv(OUT/f"{split}_{tag}_images.csv",rows)
        images[tag] = rows
        unit = rows
        if split != "external":
            unit = patients[tag] = aggregate_patients(rows)
            write_csv(OUT/f"{split}_{tag}_patients.csv",unit)
        if split == "val":
            # 每种评分方式独立在内部验证患者上定阈值，内部测试和外部图像复用该阈值。
            thresholds[tag] = select_youden_threshold(unit)
        scores[tag] = metrics_from_rows(unit,thresholds[tag])
    write_csv(OUT/f"{split}_measurements.csv",[
        dict(image_id=img,local_logit=float(local[i,0]),**dict(zip(lr["names"],desc[i].tolist())))
        for i,img in enumerate(d["images"])])
    if split == "test":
        scores["paired_patient_auroc"] = {b+" minus "+a:paired_bootstrap_difference(patients[a],patients[b])
                                           for a,b in [("plain","U-A"),("plain","U-B"),("U-A","U-B"),("U-A","U-C"),("U-B","U-C")]}
    return scores, images


def stratified_results(ds, d, predictions):
    """在预测封存后使用测试标注计算 Dice 和占比分层；分组界值由训练患者确定。"""
    train = read_csv(MAN/"train_auxiliary_masks.csv")
    counts = Counter(r["patient_id"] for r in train)
    pairs = sorted((float(r["occupancy"]),1/counts[r["patient_id"]]) for r in train)
    cumulative = np.cumsum([v for _,v in pairs])
    cuts = [pairs[np.searchsorted(cumulative,q*cumulative[-1])][0] for q in (.25,.50)]
    occ = {r["image_id"]:float(r["occupancy"]) for r in read_csv(MAN/"test_auxiliary_masks.csv")}
    rows = []
    for i,sample in enumerate(ds):
        assert sample["image_id"] == d["images"][i]
        mask,valid = d["x"][i,1:].cpu().bool()
        gt = (F.avg_pool2d(sample["mask_coverage"][:1],4)[0]>=.5) & valid
        den=int(mask.sum()+gt.sum())
        group=["low","middle","high"][int(np.searchsorted(cuts,occ[sample["image_id"]],side="left"))]
        rows.append(dict(image_id=sample["image_id"],group=group,dice=2*int((gt&mask).sum())/den if den else 1.))
    write_csv(OUT/"test_dice.csv",rows)
    groups={}
    for name in ["all","low","middle","high"]:
        ix=[i for i,row in enumerate(rows) if name=="all" or row["group"]==name]
        groups[name]=dict(images=len(ix),mean_dice=float(np.mean([rows[i]["dice"] for i in ix])),
                          image_auroc={tag:metrics_from_rows([pred[i] for i in ix])["auroc"] for tag,pred in predictions.items()})
    return dict(cutpoints=cuts,groups=groups)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=False)
    # 两个整图模型都独立训练到预设预算，由各自的内部验证集选取检查点。
    def restore(name):
        weights = JOB/name/"best.pth"
        assert sha256_file(weights) == read_json(JOB/name/"inference.json")["checkpoint_sha256"]
        ck = torch.load(weights, weights_only=True, map_location="cpu")
        assert ck["architecture"] == name
        model = EncoderClassifier(name).cuda().eval().requires_grad_(False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        return model, ck["preprocessing"]
    encoder, preprocessing = restore("gated")
    plain, plain_preprocessing = restore("plain")
    assert plain_preprocessing == preprocessing
    prep = PreprocessConfig(**preprocessing)
    frozen = JOB/"gated/best.pth"
    training=cache(encoder,dataset("train",prep,True),True)
    decoder=train_decoder(training)
    train=readout_inputs(decoder,training,True)
    del training
    lr=fit_lr(train)
    val=readout_inputs(decoder,cache(encoder,dataset("val",prep),False,plain))
    seed_everything(SEED)
    head,_=cnn.train(SEED,train,val,OUT)
    del train
    thresholds={}
    results={"seed":SEED,"encoder_sha256":sha256_file(frozen),"plain_sha256":sha256_file(JOB/"plain/best.pth"),"decoder_sha256":sha256_file(OUT/"decoder.pth")}
    results["val"],_=evaluate("val",val,lr,head,thresholds)
    write_json(OUT/"locked_thresholds.json",thresholds)
    del val
    for split in ("test","external"):
        data=readout_inputs(decoder,cache(encoder,dataset(split,prep),False,plain))
        results[split],pred=evaluate(split,data,lr,head,thresholds)
        if split=="test":
            results["occupancy"]=stratified_results(dataset("test",prep,True),data,pred)
        del data
    write_json(OUT/"results.json",results)
    print("Four groups completed",flush=True)


if __name__ == "__main__":
    main()
