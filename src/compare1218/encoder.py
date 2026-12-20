from pathlib import Path
import sys,time,json,hashlib,csv
import torch,numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'adapt'))
from datasets import ImagePreprocessor,PreprocessConfig
from utils.checkpoint import restore_model
lab=root.parent
torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def path(name,s):
 rep=lab/f'seed{s}-replication/runs'
 if name=='A3':return rep/'A3_parallel_gated'/'best.pth'
 if name=='A1' and s!=27:return rep/'A1_serial'/'best.pth'
 if name in ['R','A2']:
  if s==27:return lab/f'validation1214/formal/{name}_27/best.pth'
  return rep/('carrier' if name=='R' else 'A2_parallel_fixed')/'best.pth'
 tag=f'{name}_{s}'
 for dir in [root/tag, root/'incoming'/tag]:
  p=dir/'best.pth'
  if (dir/'DONE.json').exists() and p.is_file():
   assert sha(p)==json.loads((dir/'DONE.json').read_text())['best']
   return p
 return None
def images(k,prep):
 folder=lab/'medmambaMAE/data'/('busi' if k=='external' else 'busbra')
 rec=list(csv.DictReader((folder/(k+'.csv')).open(encoding='utf-8-sig')))
 imgs=[]
 for r in rec:
  p=folder/r['image_path']
  assert sha(p)==r['file_sha256']
  imgs.append(prep(p)[0])
 return np.array([x['image_id'] for x in rec]),torch.stack(imgs)
@torch.no_grad()
def collect():
 (root/'encoder').mkdir(exist_ok=True)
 for s in [17,7,27]:
  names=['R','A1','A2','A3','CBAM','CA','AFF']
  inputs={};prep0=None
  for n in names:
   d=root/'encoder'/f'{s}_{n}.npz'
   if d.exists():continue
   p=path(n,s)
   if p is None:continue
   model,ck=restore_model(p,'cuda',backend='torch')
   assert ck['config']['training']['seed']==s and ck['kind']=='best'
   assert model.config.stages==([] if n=='R' else [2,3])
   if n!='R':assert model.config.fusion==dict(A1='serial',A2='fixed',A3='gated',CA='coord',CBAM='cbam',AFF='aff')[n]
   if prep0 is None:prep0=ck['preprocessing']
   assert prep0==ck['preprocessing']
   prep=ImagePreprocessor(PreprocessConfig(**prep0))
   data={'digest':sha(p)}
   for k in ['val','test','external']:
    if k not in inputs: inputs[k]=images(k,prep)
    ids,x=inputs[k]
    pred=torch.cat([model(z.cuda()[:,None].expand(-1,3,-1,-1).contiguous()).flatten().cpu() for z in x.split(6)]).numpy()
    assert np.isfinite(pred).all()
    if n=='A3':
     with np.load(root/f'qc/{s}_{k}/qc.npz') as a:
      assert np.array_equal(ids,a['images']) and max(abs(a['A3']-pred))<1e-3
    data[k]=pred;data[k+'_ids']=ids
   np.savez(d,**data)
   print('ENCODED',s,n,flush=True)
  if all((root/'encoder'/f'{s}_{n}.npz').is_file() for n in names):
   for k in ['val','test','external']:
    dest=root/'encoder'/f'{s}_{k}.npz'
    if dest.exists():continue
    data={}
    for n in names:
     with np.load(root/'encoder'/f'{s}_{n}.npz') as z:
      if 'images' in data:assert np.array_equal(z[k+'_ids'],data['images'])
      data['images']=z[k+'_ids'];data[n]=z[k]
    np.savez(dest,**data)
if __name__=='__main__':collect()
