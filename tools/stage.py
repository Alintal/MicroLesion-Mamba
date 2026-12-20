"""按重复实验编号调用旧实验入口，不改变原始训练参数。"""
from pathlib import Path
import argparse,subprocess,sys,os
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("task",choices=["features","encoders","transfer"])
p.add_argument("--repeat",choices=["1","2","3"],default="1")
p.add_argument("--backbone",choices=["unet","convneur"],default="unet")
p.add_argument("--plan",action="store_true")
a=p.parse_args()
rep,key={"1":("重复一",17),"2":("重复二",7),"3":("重复三",27)}[a.repeat]
def call(*args):
    if a.plan:
        print(a.task,rep,args[0])
    else:subprocess.run([sys.executable,"-B",*args],cwd=root,check=True)
if a.task=="encoders":
    call("src/compare1218/jobs2.py","adapt",*[f"{k}_{key}" for k in ("CBAM","CA","AFF","A1")])
elif a.task=="features":
    call("src/morph/scripts/train_local_morphology.py","fit","--cache",f"private/morph/{rep}","--out",
         f"src/seed{key}-replication/morph","--a3",f"runs/main/A3_{rep}/best.pth","--seed",str(key),
         "--device","cuda","--modes","morph_dynamic")
else:
    if a.backbone=="convneur" and a.repeat!="1":sys.exit("此主干没有对应的原配置")
    folder=root/"src"/a.backbone
    os.environ["PYTHONPATH"]=os.pathsep.join(map(str,[folder/"encoder_source",folder]))
    for name in ("plain","gated"):
        call(f"src/{a.backbone}/encoder_source/train.py","--config",f"configs/{a.backbone}/{rep}/{name}.json")
