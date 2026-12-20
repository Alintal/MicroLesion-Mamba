from pathlib import Path
import sys,json,csv,hashlib,time,os
import numpy as np,torch
from torch.nn import functional as F
root=Path(__file__).resolve().parent
lab=root.parent
sys.path[:0]=[str(root/'orig'),str(lab/'validation1214/regional')]
from datasets import ImagePreprocessor,PreprocessConfig
from utils.checkpoint import restore_model
from local_morphology import LocalMorphology,image_fields
torch.set_num_threads(1)
torch.backends.cudnn.allow_tf32=False
dev='cuda'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs(k):
 folder=lab/'medmambaMAE/data'/('busi' if k=='external' else 'busbra')
 rec=list(csv.DictReader((folder/(k+'.csv')).open(encoding='utf-8-sig')))
 assert len(rec)==len(set(r['image_id'] for r in rec))==dict(train=1303,val=191,test=381,external=645)[k]
 return rec,[folder/r['image_path'] for r in rec]
@torch.inference_mode()
def work(s):
 wd=lab/f'seed{s}-replication'
 a=wd/'runs/A3_parallel_gated/best.pth';b=wd/'morph/morph_dynamic/classifier.pth'
 model,ck=restore_model(a,dev,backend='torch');model.eval()
 assert ck['config']['training']['seed']==s and model.config.fusion=='gated'
 prep=ImagePreprocessor(PreprocessConfig(**ck['preprocessing']))
 loc=LocalMorphology(42,85,True)
 state=torch.load(b,map_location='cpu',weights_only=True)
 assert state['source_sha256']==sha(a)
 prefix='modules_by_stage.3.local_evidence.'
 loc.load_state_dict({k[len(prefix):]:v for k,v in state['model_state_dict'].items() if k.startswith(prefix)},strict=True)
 loc.eval().to(dev)
 memo={}
 def hook(name):
  def capture(m,i,o):memo[name]=o
  return capture
 l2,l3=model.modules_by_stage['2'],model.modules_by_stage['3']
 for m,n in [(l2,'E2'),(l2.spatial_norm,'u2'),(l3.spatial_norm,'u3'),(l3.spatial_mamba,'g3')]:m.register_forward_hook(hook(n))
 for k in ('train','val','test','external'):
  tar=root/'qc'/f'{s}_{k}';tar.mkdir(parents=True,exist_ok=True)
  if (tar/'ok.json').is_file():continue
  rec,paths=inputs(k);n=len(rec)
  print('BEGIN',s,k,n,time.ctime())
  e=np.lib.format.open_memmap(tar/'e2.npy',mode='w+',shape=(n,128,32,32),dtype='f')
  dat={};started=time.time()
  for i in range(0,n,6):
   ix=slice(i,i+6);memo.clear()
   for p,r in zip(paths[ix],rec[ix]):assert sha(p)==r['file_sha256']
   x=torch.stack([prep(p) for p in paths[ix]]).to(dev)
   z=model(x).flatten();gray,v=image_fields(x)
   q=loc.locate(memo['u2'],memo['u3'],memo['g3'],gray).sigmoid()
   m=loc.binary_mask(q,v);h=loc.from_mask(m,gray,v);u=loc.score(h).flatten()
   E=memo['E2'];e[ix]=E.cpu().numpy()
   t=F.avg_pool2d(q*v,2);vv=F.avg_pool2d(v,2)
   ring=(F.max_pool2d(t,7,1,3)-F.max_pool2d(t,3,1,1)).clamp_min(0)*vv
   ring=torch.where(ring.sum((2,3),keepdim=True)<1e-10,vv,ring)
   def pool(w):return (E*(w/w.sum((2,3),keepdim=True).clamp_min(1e-12))).sum((2,3))
   for key,arr in dict(Q=q[:,0],V=v[:,0],M=m[:,0].bool(),H=h,A3=z,O_z14=u,O2_PostL=pool(t),O2_PostS=pool(ring)).items():
    tarr=arr.cpu().numpy()
    assert np.isfinite(tarr).all(),key
    dat.setdefault(key,[]).append(tarr)
   if i%300==0:print(s,k,i,round(time.time()-started,1))
  e.flush();del e
  dat={k2:np.concatenate(q2) for k2,q2 in dat.items()}
  ids=np.array([r['image_id'] for r in rec])
  np.savez_compressed(tar/'qc.npz',images=ids,**{key:dat[key] for key in dat if key not in ['Q','V']})
  np.save(tar/'q.npy',dat['Q']);np.save(tar/'v.npy',dat['V'])
  meta=dict(A3=sha(a),B4=sha(b),n=n,sec=time.time()-started,qc=sha(tar/'qc.npz'))
  (tar/'ok.json').write_text(json.dumps(meta));print('DONE',s,k,meta['sec'])
if __name__=='__main__':
 for seed in [17,7,27]:work(seed)
