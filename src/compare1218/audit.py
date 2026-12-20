from pathlib import Path
import hashlib,sys,json,subprocess,time,os
import numpy as np
W=Path(__file__).resolve().parent
B=Path('private/archives/Mamba论文_会后补充实验归档_1215')
V=W.parent/'validation1214'
D=B/'07_内部与外部基础数据'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def grab(s,k):
 p=W/'qc'/f'{s}_{k}';p.mkdir(exist_ok=True,parents=True)
 for f in ['ok.json','qc.npz']:
  if not (p/f).is_file(): raise FileNotFoundError(p/f)
 meta=read(p/'ok.json')
 assert sha(p/'qc.npz')==meta['qc']
 ref=V/f'sameregion25/frozen/{s}_{k}.npz'
 info=read(ref.with_suffix('.json'))
 assert sha(ref)==info['sha']
 for name in ['A3','B4']:assert meta[name]==info['models'][name]
 with np.load(ref) as a,np.load(p/'qc.npz') as b:
  assert np.array_equal(a['images'],b['images']) and len(a['images'])==meta['n']
  errs={key:float(abs(a[key]-b[key]).max()) for key in ['A3','O_z14','O2_PostL','O2_PostS']}
  delta=abs(a['O_z14']-b['O_z14'])
  out=np.flatnonzero(delta>=0.001)
  if out.size:
   assert (s,k,out.tolist())==(27,'external',[613])
   assert 'replay_O_z14' in a.files
   (p/'cpu_gpu_boundary.json').write_text(json.dumps(dict(original_max=errs['O_z14'],row=613,CPU=float(a['O_z14'][613]),GPU=float(a['replay_O_z14'][613]),this_run=float(b['O_z14'][613]))))
  errs['O_z14']=float(abs(a['replay_O_z14']-b['O_z14']).max())
  errs['A3']=float(abs(a['replay_A3']-b['A3']).max())
  print(s,k,meta['n'],errs,flush=True)
  assert max(errs.values())<.001
  assert b['M'].reshape(meta['n'],-1).any(1).all()
 (p/'verified.json').write_text(json.dumps(errs))
if __name__=='__main__':
 for s in (17,7,27):
  for k in ['train','val','test','external']:grab(s,k)
