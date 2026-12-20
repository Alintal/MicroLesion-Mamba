import os,sys,json,hashlib,time,fcntl
from pathlib import Path
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d/sys.argv[1]))
import torch
from pilot import config
from train import fit
from utils.checkpoint import restore_model
def run(code):
 name,s=code.split('_');s=int(s)
 cfg=config('A3',s,d/code)
 cfg['model']['fusion']={'A1':'serial','AFF':'aff','CBAM':'cbam','CA':'coord'}[name]
 assert set(cfg['data'])=={'train_manifest','val_manifest','preprocessing'}
 assert cfg['training']['amp'] and cfg['training']['epochs']==150 and torch.cuda.is_available()
 path=d/(code+'.json')
 out=d/code
 if (out/'DONE.json').exists():return
 if path.exists():assert json.loads(path.read_text())==cfg
 else:path.write_text(json.dumps(cfg,indent=2))
 print('RUN',code,torch.cuda.get_device_name(),time.ctime(),flush=True)
 last=out/'last.pth'
 fit(str(path),resume=str(last) if last.is_file() else None)
 hist=[json.loads(l) for l in (out/'history.jsonl').read_text().splitlines()]
 assert [x['epoch'] for x in hist]==list(range(150))
 assert all(x['training']['samples']==744 and x['training']['updates']>0 and x['validation']['n']==107 for x in hist)
 net,_=restore_model(out/'best.pth','cpu')
 assert all(torch.isfinite(p).all() for p in net.parameters())
 digest=hashlib.sha256((out/'best.pth').read_bytes()).hexdigest()
 assert json.loads((out/'inference.json').read_text())['checkpoint_sha256']==digest
 (out/'DONE.json').write_text(json.dumps(dict(best=digest,epochs=150,finished=time.time())))
 print("VERIFIED",code,time.ctime(),flush=True)
if __name__=='__main__':
 with (d/'gpu2.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for job in sys.argv[2:]:run(job)
