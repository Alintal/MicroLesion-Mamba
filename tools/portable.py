"""从连续预测计算全部表格。只用标准库。"""
from pathlib import Path
import csv, hashlib, io, json, math, statistics, subprocess, sys
from datetime import datetime
from itertools import groupby
from cutoff import median

ROOT=Path(__file__).resolve().parents[1]
def require(ok,msg):
    if not ok:raise ValueError(msg)
def score(rows, model, threshold):
    """按相同分数分组，AUROC 对平局计半，AP 按召回增量加权精确率。"""
    pairs=[(float(r[model]),int(r["label"])) for r in rows]
    require((threshold is None or math.isfinite(threshold)) and all(math.isfinite(p) and y in (0,1) for p,y in pairs),"阈值、概率或标签异常")
    pos=sum(y for p,y in pairs)
    neg=len(pairs)-pos
    require(pos and neg,"分组缺少某一类别")
    tp=fp=0
    wins2=0
    ap=0.0
    for _,group in groupby(sorted(pairs,reverse=True),key=lambda a:a[0]):
        ys=[y for p,y in group]
        a=sum(ys)
        b=len(ys)-a
        wins2+=a*(2*(neg-fp)-b)
        tp+=a
        fp+=b
        ap+=(a/pos)*(tp/(tp+fp))
    if threshold is None:return wins2/(2*pos*neg),ap,None,None,None
    tp=sum(y for p,y in pairs if p>=threshold)
    fp=sum(1-y for p,y in pairs if p>=threshold)
    return wins2/(2*pos*neg),ap,tp/pos,(neg-fp)/neg,2*tp/(pos+tp+fp)

def save(f,rows):
    with f.open("x",encoding="utf-8-sig",newline="") as fp:csv.writer(fp).writerows(rows)
def main(path,table=None):
    path=Path(path)
    meta=json.loads((path/"manifest.json").read_bytes())
    require(meta["schema"]==1,"输入版本不匹配")
    def read(name):
        data=(path/(name+".csv")).read_bytes()
        require(hashlib.sha256(data).hexdigest()==meta["files"][name+".csv"],"文件校验失败 "+name)
        return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    cut=median(read("training"))
    require(cut==meta["cutoff"],"训练分组阈值不一致")
    print("患者等权中位数",cut,flush=True)
    stats=[["dataset","gr","N","pos","n","cpos"]]
    rows=[["dataset","gr","tab","model","重复实验","auc","ap","sen","spe","f1"]]
    selected={}
    for name in ("BUS-BRA","BUSI","BrEaST","OASBUD"):
        items=[r for r in read(name) if float(r["occupancy"])<=cut]
        selected[name]=items
        positive=[r for r in items if int(r["label"])==1]
        stats.append([name,"q50",len(items),len(positive),len({r["cluster"] for r in items}),len({r["cluster"] for r in positive})])
    groups={}
    for job in read("runs"):
        ds=job["dataset"]
        th=float(job["threshold"]) if job["threshold"] else None
        vals=score(selected[ds],job["id"],th)
        rows.append([ds,"q50",job["tab"],job["model"],job["repeat"],*vals])
        if job["tab"]=="53":
            groups.setdefault((ds,job["model"]),[]).append(vals)
    out=ROOT/"runs"/("replay_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    save(out/"data.csv",rows)
    save(out/"samples.csv",stats)
    summary=[["数据集","模型","AUROC","AP","敏感度（%）","特异度（%）","F1（%）"]]
    for (ds,model),values in groups.items():
        vals=[statistics.mean(g) for g in zip(*values)]
        summary.append([ds,"Oring" if model=="O_ring" else model,*[f"{v:.4f}" if i<2 else f"{100*v:.2f}" for i,v in enumerate(vals)]])
    save(out/"table-5-3.csv",summary)
    print("逐图重算输出",out,flush=True)
    subprocess.run([sys.executable,"-B",str(ROOT/"tools"/"verify.py"),"--recomputed",str(out),*(["--table",table] if table else [])],check=True)
if __name__=="__main__":main(*sys.argv[1:])
