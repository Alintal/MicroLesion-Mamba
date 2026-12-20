"""以接收者的工程根目录为基准。训练、续训和推理调用原始模型实现。"""
from pathlib import Path
import argparse, ast, json, os, subprocess, sys
from datetime import datetime

ROOT=Path(__file__).resolve().parent
CORE=ROOT/"src/validation1214/src"
REPS={"1":"重复一","2":"重复二","3":"重复三"}
def groups():
    return ast.literal_eval(next(n.value for n in ast.parse((CORE/"pilot.py").read_text("utf8")).body
        if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","")=="GROUPS"))
def call(*args):
    subprocess.run([sys.executable,"-B",*map(str,args)],check=True,cwd=ROOT)
def put(f,payload):
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
def need(f):
    if not f.is_file():raise ValueError("缺少文件 "+str(f)+"，请按 README.md 准备输入。")
def load(f):
    return json.loads(f.read_text("utf-8-sig"))
def run_one(opt,model,rep):
    tag=model+"_"+REPS[rep]
    data=opt.data.resolve()
    dest=opt.work.resolve()/tag
    best,last,inf=[dest/k for k in ("best.pth","last.pth","inference.json")]
    if not (data/"train.csv").exists() and (data/"metadata.csv").is_file() and not inf.exists():
        split=data/"splits"
        if not (split/"preprocessing.json").is_file():
            print("首次准备划分，输入",data/"metadata.csv",flush=True)
            if opt.plan:return
            call("src/medmambaMAE/prepare_data.py","--metadata",data/"metadata.csv","--root",data,"--output-dir",split)
        data=split
    elif not (data/"train.csv").exists() and (data/"splits/test.csv").is_file():
        data=data/"splits"
    test=opt.test.resolve() if opt.test else data/"test.csv"
    tests=[("",test)]
    if opt.all_tests:
        tests=[("busbra",test),*((name,data.parent/name/"external.csv") for name in ("busi","breast","oasbud"))]
        for name,manifest in tests:need(manifest)
        print("推理顺序：BUS-BRA、BUSI、BrEaST、OASBUD",flush=True)
    now=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    predict=opt.work.resolve().parent/"predict"/tag/now
    if inf.is_file() and not best.is_file():
        raise ValueError("已有 inference.json，缺少对应 best.pth，请补齐。")
    if last.is_file() and not best.is_file():
        raise ValueError("续训须同时保留 best.pth 和 last.pth。")
    if inf.is_file():action="直接推理"
    elif last.is_file():action="断点续训"
    elif best.is_file():action="验证集定阈值后推理"
    else:action="从头训练"
    print(f"[{tag}] {action} | {dest}",flush=True)
    if action in ("直接推理","验证集定阈值后推理") or opt.test:need(test)
    if action=="验证集定阈值后推理":need(data/"val.csv")
    if action in ("从头训练","断点续训"):
        if not (data/"train.csv").exists():
            raise ValueError("尚未放入训练数据，详见 docs/setup.md。复算表 5-3 请运行 python run.py replay --table 5-3。")
        if action=="从头训练" and dest.exists() and any(dest.iterdir()):
            raise ValueError("训练目录已有其他记录，请使用 --work 指定新的空目录。")
        for n in ("train.csv","val.csv","preprocessing.json"):need(data/n)
        if opt.plan:return
        cfg=load(CORE/"protocol.json")
        stages,fusion,op=groups()[model]
        cfg["model"].update(stages=stages,fusion=fusion,sequence_op=op,local_mode="none",backend="torch")
        cfg["training"].update(seed={"1":17,"2":7,"3":27}[rep],device=opt.device)
        cfg["data"]={k:str(data/Path(v).name) for k,v in cfg["data"].items() if k!="test_manifest"}
        cfg["output_dir"]=str(dest)
        config=opt.work.resolve().parent/"configs"/(tag+".json")
        put(config,cfg)
        args=[CORE/"train.py","--config",config]
        if last.is_file():args+=["--resume",last]
        if opt.stop_after:args+=["--stop-after",opt.stop_after]
        call(*args)
        if not inf.is_file():
            if not opt.stop_after:raise ValueError("训练结束未生成 inference.json。")
            print("已保存轮末检查点。去掉 --stop-after 后用相同命令继续。")
            return
        if not test.is_file():
            print("已完成训练，未提供 test.csv，跳过推理。")
            return
    elif opt.plan:return
    elif not inf.is_file():
        call(CORE/"evaluate.py","--checkpoint",best,"--output",inf,"--validation",data/"val.csv","--device",opt.device)
    info=load(inf)
    # 曾经保存的路径可来自另一台机器。原 predict.py 仍严格校验检查点哈希。
    info["checkpoint"]=str(best)
    local=predict/"inference.json"
    put(local,info)
    for name,manifest in tests:
        results=predict/name/"images"
        call(CORE/"predict.py","--inference",local,"--manifest",manifest,"--unit","image",
             "--output-dir",results,"--device",opt.device,"--expected-model",model,"--expected-repeat",rep)
        print("逐图预测",results/"image_predictions.csv")

def main():
    p=argparse.ArgumentParser(description="第五章实验。默认自动启动 A3；check 核表；replay 逐图复算。")
    p.add_argument("task",choices=["auto","check","replay","configs","doctor","smoke","check-data"],nargs="?",default="auto")
    p.add_argument("--model",choices=[*groups(),"both","all"],default="A3")
    p.add_argument("--repeat",choices=["1","2","3","all"],default="1")
    p.add_argument("--data",type=Path,default=ROOT/"data/busbra")
    p.add_argument("--work",type=Path,default=ROOT/"runs/main")
    tests=p.add_mutually_exclusive_group()
    tests.add_argument("--test",type=Path)
    tests.add_argument("--all-tests", action="store_true", help="完成整图训练后，依次推理四个数据集")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--stop-after",type=int)
    p.add_argument("--plan",action="store_true",help="检查入口与文件，不加载模型")
    p.add_argument("--input",type=Path)
    p.add_argument("--table",choices=["5-1","5-3","5-4","5-5","5-6","5-6a","5-6b","5-7","5-8"])
    a=p.parse_args()
    if a.task=="check-data":call("tools/check_data.py")
    elif a.task=="doctor":
        print("Python",sys.version.split()[0])
        import torch, torchvision, sklearn, numpy, PIL
        print("PyTorch",torch.__version__,"torchvision",torchvision.__version__,"sklearn",sklearn.__version__)
        print("CUDA runtime",torch.version.cuda)
        if torch.cuda.is_available():
            print("GPU",torch.cuda.get_device_name(0))
            print("CUDA tensor check",torch.ones(1,device="cuda").item())
        elif a.device=="cuda":raise ValueError("CUDA 不可用，请核对驱动与 PyTorch 安装。")
        else:print("CPU 环境。GPU 训练请先安装适配的 PyTorch。")
    elif a.task=="smoke":call("tools/smoke.py")
    elif a.task=="check":
        if a.table:call("tools/verify.py","--table",a.table,"--detail")
        else:call("tools/check.py")
    elif a.task=="configs":call("tools/make_configs.py","--data",a.data.resolve())
    elif a.task=="replay":
        path=a.input.resolve() if a.input else ROOT/"private/inputs"
        need(path/"manifest.json")
        call("tools/portable.py",path,*([a.table] if a.table else []))
    else:
        if a.table or a.input:p.error("逐图复算请使用 python run.py replay")
        models=list(groups()) if a.model=="all" else ["R","A3"] if a.model=="both" else [a.model]
        for rep in (REPS if a.repeat=="all" else [a.repeat]):
            for m in models:run_one(a,m,rep)
if __name__=="__main__":
    os.environ["PYTHONUTF8"]="1"
    try:main()
    except ModuleNotFoundError as e:
        sys.exit("缺少依赖 "+str(e.name)+"，请在当前环境执行 python -m pip install -r requirements.txt")
    except (ValueError,FileNotFoundError,subprocess.CalledProcessError) as e:
        sys.exit(str(e))
