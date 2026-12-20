from pathlib import Path
import tempfile,sys,subprocess,shutil,os,json,csv
from PIL import Image
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS","2")
with tempfile.TemporaryDirectory(prefix="chapter5-proof-") as tmp:
    first=Path(tmp)/"first"
    root=Path(__file__).resolve().parents[1]
    first.mkdir()
    shutil.copy2(root/"run.py",first/"run.py")
    for comp in ("src/medmambaMAE","src/validation1214/src"):
        shutil.copytree(root/comp,first/comp,ignore=shutil.ignore_patterns("runs","__pycache__","data","*.pth","*.npz","*.jpg","*.png","*.csv"))
    print("合成图片，仅验证训练、续训、推理。临时目录退出后自动清理。",flush=True)
    d=first/"data/busbra"
    d.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(42)
    with (d/"metadata.csv").open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['image_path','patient_id','label'])
        for i in range(20):
            Image.fromarray(rng.integers(0,255,(57,55),dtype=np.uint8)).save(d/f"test{i}.png")
            w.writerow([f'test{i}.png',f'p{i}',i%2])
    f=first/"src/validation1214/src/protocol.json"
    cfg=json.loads(f.read_text('utf8'));cfg["training"].update(epochs=2,warmup_epochs=0)
    f.write_text(json.dumps(cfg),encoding='utf8')
    def go(*args):
        print("TEST",args,flush=True)
        subprocess.run([sys.executable,"-B","run.py",*args],check=True,cwd=first)
    go("--stop-after","1")
    second=Path(tmp)/"relocated"
    assert first.resolve().parent==Path(tmp).resolve() and second.resolve().parent==Path(tmp).resolve()
    first.rename(second)
    first=second
    go()
    go()
    z=first/"runs/main/A3_重复一"
    assert len((z/"history.jsonl").read_text().splitlines())==2
    assert len(list((first/"runs/predict").rglob("image_predictions.csv")))==2
    print("OK Auto train + resume + infer",flush=True)
