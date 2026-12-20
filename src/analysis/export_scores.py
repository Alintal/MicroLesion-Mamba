"""将原计算程序对齐的逐图连续分数导出为按表复算用的私有输入，不导出原始标识。"""
import csv, hashlib, io, json, math, os
from pathlib import Path

def encode(rows):
    stream=io.StringIO(newline="")
    csv.writer(stream).writerows(rows)
    return stream.getvalue().encode("utf-8-sig")

class ScoreBundle:
    def __init__(self,path,cut):
        self.dest=Path(path)
        self.cut=cut
        self.data={}
        self.runs=[]
        self.cohorts={}
        self.clusters={}
        self.groups={}
        self.tables={"53":"5-3","54":"5-4","55":"5-5","56":"5-6","58":"5-7","U-Net":"5-8","ConvNeur-M1":"5-8"}

    def add(self,name,code,model,rep,p,th,x,y,cl):
        seq=self.clusters.setdefault(name,{})
        rows=[(i,float(a),int(b),seq.setdefault(str(c),len(seq)+1)) for i,(a,b,c) in enumerate(zip(x,y,cl),1)]
        if self.cohorts.setdefault(name,rows)!=rows or len(p)!=len(rows):
            raise ValueError("图像顺序或样本数不一致")
        n=len(self.runs)+1
        self.runs.append([n,self.tables[code],code,name,model,rep,th])
        self.groups.setdefault(name,[]).append((n,p))

    def finish(self):
        with Path(os.environ['CH5_TRAIN']).open(encoding='utf-8-sig',newline='') as f:
            tr=list(csv.DictReader(f))
        if len({r["image_id"] for r in tr})!=len(tr):raise ValueError("训练集图像重复")
        patient={}
        train=[["image_id","patient_id","occupancy"]]
        for i,r in enumerate(tr,1):
            if not r["patient_id"]:raise ValueError("训练分组缺失")
            train.append([i,patient.setdefault(r["patient_id"],len(patient)+1),r["occupancy"]])
        files={"training.csv":encode(train),"runs.csv":encode([["id","table","tab","dataset","model","repeat","threshold"],*self.runs])}
        for name,items in self.groups.items():
            data=[["row","occupancy","label","cluster",*[str(i) for i,p in items]]]
            for j,obs in enumerate(self.cohorts[name]):
                data.append([*obs,*[repr(float(p[j])) for _,p in items]])
            files[name+".csv"]=encode(data)
        metadata={"schema":1,"cutoff":float(self.cut),"files":{key:hashlib.sha256(blob).hexdigest() for key,blob in files.items()}}
        self.dest.mkdir(exist_ok=False,parents=True)
        for name,blob in files.items():(self.dest/name).write_bytes(blob)
        (self.dest/"manifest.json").write_text(json.dumps(metadata),encoding="utf-8")
