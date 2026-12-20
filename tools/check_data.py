"""检验原始清单、影像、掩膜与论文逐图输入。不会创建模型或训练文件。"""
import csv, hashlib, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
from cutoff import median

root = Path(__file__).resolve().parents[1]
data = root / "data"
inputs = root / "private/inputs"

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda:fp.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def need(ok,message):
    if not ok:raise ValueError(message)

def check(item):
    folder,row,a=item
    image=folder/row["image_path"]
    need(not Path(row["image_path"]).is_absolute() and sha(image)==row["file_sha256"],str(image))
    with Image.open(image) as im:
        shape=im.size
    union=None
    for mask in a["mask_paths"].split(";"):
        need(not Path(mask).is_absolute(),mask)
        with Image.open(folder/mask) as im:
            if folder.name!="oasbud":need(im.size==shape,mask)
            val=np.asarray(im.convert("L"))>0
        union=val if union is None else (val|union)
    need(abs(float(a["occupancy"])-float(union.mean()))<1e-12,"标注占比不符 "+a["image_id"])

def main():
    train=data/"busbra/train.csv"
    pre=json.loads((train.parent/"preprocessing.json").read_text(encoding="utf8"))
    need(sha(train)==pre["training_manifest_sha256"],"训练清单与预处理配置不匹配")
    t=rows(train.parent/"train_auxiliary_masks.csv")
    cut=median(t)
    need(cut==json.loads((inputs/"manifest.json").read_text(encoding="utf8"))["cutoff"],"分组界值不同")
    print("训练集患者加权中位数",cut,flush=True)
    allpred=rows(root/"records/过程记录/02_主结果/表5-3_逐图复算输入.csv")
    patients=set()
    files=set()
    count=0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for tag,name,source,parts in [
            ("busbra","BUS-BRA","BRA",[("train",1303),("val",191),("test",381)]),
            ("busi","BUSI","BUSI",[("external",645)]),
            ("breast","BrEaST","Br",[("external",252)]),
            ("oasbud","OASBUD","OASBUD",[("external",196)])]:
            folder=data/tag
            aux={a["image_id"]:a for a in rows(folder/"auxiliary_masks.csv")}
            for part,n in parts:
                batch=rows(folder/(part+".csv"))
                ids=[r["image_id"] for r in batch]
                need(len(batch)==len(set(ids))==n,tag+" 清单不符")
                need(not files.intersection(r["file_sha256"] for r in batch),tag+" 存在跨集合相同图像")
                files.update(r["file_sha256"] for r in batch)
                if tag=="busbra":
                    pids={r["patient_id"] for r in batch}
                    need("" not in pids and not pids.intersection(patients),"患者跨集合")
                    patients.update(pids)
                    need(rows(folder/(part+"_auxiliary_masks.csv"))==[aux[k] for k in ids],part+" 辅助清单不匹配")
                list(pool.map(check,[(folder,r,aux[r["image_id"]])for r in batch]))
                count+=n
                result=""
                if part in ("external","test"):
                    ref=rows(inputs/(name+".csv"))
                    for rep in ("重复一","重复二","重复三"):
                        raw=[r for r in allpred if r["source"]==source and r["重复实验"]==rep]
                        need([r["image"] for r in raw]==ids and len(ref)==n,tag+" 图像顺序不符")
                        for r,q,z in zip(batch,raw,ref):
                            occ=float(aux[r["image_id"]]["occupancy"])
                            need(r["label"]==q["label"]==z["label"] and abs(occ-float(q["occupancy"]))<1e-12 and abs(occ-float(z["occupancy"]))<1e-12,r["image_id"])
                    sub=[r for r in batch if float(aux[r["image_id"]]["occupancy"])<=cut]
                    result=f"  低占比组 {len(sub)} 幅，其中恶性 {sum(int(r['label']) for r in sub)} 幅"
                print(name,part,n,"幅",result,flush=True)
    print("通过：",count,"幅图像、配套掩膜、原始分组和逐图预测对应关系。")
if __name__=="__main__":
    main()
