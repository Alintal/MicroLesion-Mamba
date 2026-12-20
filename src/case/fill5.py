# coding: utf-8
from pathlib import Path
import io,sys,os,csv,time,hashlib,json,zipfile
import numpy as np
from PIL import Image
V=Path('src/validation1214')
W=Path('src/compare1218')
G=W/'04_跨数据集验证与归因'
A=Path('private/archives/Mamba论文_会后补充实验归档_1215/03_分种子权重')
D=Path('data')
sys.path[:0]=[str(V/'src'),str(V/'regional')]
from utils.checkpoint import restore_model
from local_morphology import LocalMorphology,image_fields
from datasets import ImagePreprocessor,PreprocessConfig
import torch
from torch.nn import functional as F
torch.set_num_threads(3);torch.set_grad_enabled(False)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for fn,start,end in [('run24','def spatial','class Freeze'),('diagnostic24','def coverage','def projections')]:
 exec((V/f'extern24/{fn}.py').read_text(encoding='utf8').split(start)[0][:0]+start+(V/f'extern24/{fn}.py').read_text(encoding='utf8').split(start)[1].split(end)[0])
t0=time.time()
q1,q2=read(V/'extern24/frozen/lock.json')['cuts']
existing={(r['source'],r['image'],int(r['seed'])):r for r in rows(V/'extern24/diagnostic/previous_components.csv')}
allx=[];allt=[];info=[]
for src,name,part in [('BRA','BUS-BRA','test'),('BUSI','BUSI','external'),('Br','BrEaST','breast')]:
 g=np.load(G/(name+'.npz'))
 occ=g['occ'];yy=g['y']
 if src!='Br':
  X=np.load(V/f'aux16/cache/{part}_image.npy',mmap_mode='r')
  ids=np.load(W/f'qc/17_{part}/qc.npz')['images']
  base=D/('busbra' if src=='BRA' else 'busi')
  locs={r['image_id']:r for r in rows(base/('test_auxiliary_masks.csv' if src=='BRA' else 'auxiliary_masks.csv'))}
 else:
  base=D/'breast'
  locs={r['image_id']:r for r in rows(base/'auxiliary_masks.csv')}
  ids=[r['image_id'] for r in rows(base/'external.csv')]
  pre=ImagePreprocessor(PreprocessConfig(**read(V/'aux16/cache/test_image.json')['prep']))
 for j in np.r_[np.flatnonzero(occ<=q1)[:6],np.flatnonzero((occ>q1)&(occ<=q2))]:
  k=ids[j];r=locs[k]
  if src=='Br':
   raw=(base/r['mask_paths']).read_bytes()
   m=np.asarray(Image.open(io.BytesIO(raw)).convert('L'))>0
   x=pre(base/'images'/k)[0].numpy()
  else:
   m=np.logical_or.reduce([np.array(Image.open(base/b.strip()).convert('L'))>0 for b in r['mask_paths'].split(';') if b.strip()])
   x=X[j]
  assert abs(m.mean()-occ[j])<1e-8
  allx.append(x);allt.append(coverage(m,m.shape[1],m.shape[0]))
  info.append((src,k,j,int(yy[j]),float(occ[j])))
print(len(info),'cases ready',time.time()-t0,flush=True)
xall=torch.from_numpy(np.stack(allx));tall=torch.from_numpy(np.stack(allt)).float()
for s in [17,7,27]:
 root=A/f'seed{s}/PTH'
 fi=root/f'A3_{s}.pth';b=root/f'B4_{s}.pth'
 locked=read(W/f'qc/{s}_test/ok.json');assert sha(fi)==locked['A3'] and sha(b)==locked['B4']
 model,_=restore_model(fi,'cpu',backend='torch')
 loc=LocalMorphology(42,85,True)
 state=torch.load(b,map_location='cpu',weights_only=True);prefix='modules_by_stage.3.local_evidence.'
 loc.load_state_dict({k[len(prefix):]:v for k,v in state['model_state_dict'].items() if k.startswith(prefix)},strict=True)
 loc.eval()
 pars=read(V/f'fusion17/results/{s}/O/reference.json')['read']['ring']
 def infer(e):
  return ((e-pars['mean'])/pars['scale'])@np.array(pars['coef'])+pars['bias']
 N=model.backbone
 res=[];checks=[]
 for i in range(0,len(info),6):
  x=xall[i:i+6,None].expand(-1,3,-1,-1).contiguous()
  gray,valid=image_fields(x);t=tall[i:i+6,None]
  f2=model.modules_by_stage['2'](N.layer2(N.layer1(N.maxpool(N.relu(N.bn1(N.conv1(x)))))))
  m=loc.binary_mask(t,valid)
  f=loc.score(loc.from_mask(m,gray,valid)).reshape(-1).numpy()
  l,r,_,_=spatial(t,f2,valid)
  deep=infer(torch.cat([l,l-r],1).numpy().astype('d'))
  for n,(src,k,j,y,o) in enumerate(info[i:i+6]):
   if (src,k,s) in existing:
    v=existing[src,k,s]
    checks.append([abs(float(v['swapf'])-f[n]),abs(float(v['swapr'])-deep[n])])
   res.append([src,k,j,y,o,s,float(f[n]),float(deep[n])])
  if not i or i%90==0:print(s,i,'elapsed',round(time.time()-t0,2),'control',np.max(checks,0),flush=True)
 print('matched',len(checks),np.max(checks,0));assert len(checks)==18 and np.max(checks)<0.0001
 with open(f'swap5_{s}.csv','w',encoding='utf8',newline='') as h:
  wr=csv.writer(h);wr.writerow('source image idx label area seed swapf swapr'.split());wr.writerows(res)
