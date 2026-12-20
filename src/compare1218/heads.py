from pathlib import Path
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,torch,time,hashlib,csv,math,json
import numpy as np
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score,log_loss
from collections import Counter
from zonal import ZonalMorphologyEncoder
from pool10 import MultiGranularityPooling
root=Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
dev='cuda' if sys.argv[1]=='07' else 'cpu'
class Gate(nn.Module):
 def __init__(self):
  super().__init__()
  self.V=nn.Sequential(nn.Linear(128,64),nn.Tanh())
  self.U=nn.Sequential(nn.Linear(128,64),nn.Sigmoid())
  self.w=nn.Linear(64,1)
  self.fc=nn.Linear(128,1)
 def forward(self,x,valid):
  x=x.flatten(2).transpose(1,2)
  a=self.w(self.V(x)*self.U(x)).squeeze(-1)
  a=a.masked_fill(~valid,-torch.inf).softmax(-1)
  self.att=a.detach()
  return self.fc(torch.bmm(a[:,None,:],x)[:,0])
class Region(nn.Module):
 def __init__(self):
  super().__init__()
  self.z=ZonalMorphologyEncoder(in_channels=128)
  self.fc=nn.Linear(128,1)
  self.z.global_proj.requires_grad_(False);self.z.final_proj.requires_grad_(False)
 def forward(self,x,gate):
  core,bound,peri=[self.z.region_proj(q) for q in x.unbind(1)]
  bias=self.z._build_region_logit_bias(gate,x.dtype,x.device)
  y,weight=self.z.region_fusion(torch.stack([core,bound,peri*gate[:,None]],1),region_logit_bias=bias)
  self.att=weight.detach()
  return self.fc(y)
class Stats(MultiGranularityPooling):
 def forward(self,x):
  h=self.proj(x)
  return self.classifier(h+self.residual_block(h))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dataset(s,k,name,mod,out):
 d=root/'qc'/f'{s}_{k}'
 meta=json.loads((d/'ok.json').read_text())
 assert sha(d/'qc.npz')==meta['qc']
 with np.load(d/'qc.npz') as a:ids=a['images']
 n=len(ids)
 e=torch.from_numpy(np.load(d/'e2.npy',mmap_mode='c'))
 assert e.shape==(n,128,32,32)
 if name=='07':
  v=torch.from_numpy(np.load(d/'v.npy'))[:,None]
  valid=(F.avg_pool2d(v,2).flatten(1)>.5)
  assert valid.any(1).all()
  return ids,(e.to(dev),valid.to(dev))
 if name in ['10','avg']:
  x=torch.cat([mod.pool(a,mod.statistics) for a in e.split(32)])
  if k=='train':
   mod.eval()
   with torch.no_grad():torch.testing.assert_close(mod(x[:8]),MultiGranularityPooling.forward(mod,e[:8]))
  assert torch.isfinite(x).all()
  return ids,(x,)
 q=torch.from_numpy(np.load(d/'q.npy'))[:,None]
 v=torch.from_numpy(np.load(d/'v.npy'))[:,None]
 z=mod.z;mod.eval();stats=[];gates=[];audit=[]
 with torch.no_grad():
  for i in range(0,n,16):
   a=e[i:i+16];valid=v[i:i+16];prob=q[i:i+16]*valid
   masks=z.build_region_masks(prob,target_size=(32,32))
   view=F.avg_pool2d(valid,2)
   gate=masks['peritumor_gate'].flatten()
   keys=['core','boundary','peritumor']
   raw=torch.stack([z.pool(a,masks[key]*view) for key in keys],1)
   if i==0:
    original=z(a,prob)[1]
    refstats=torch.stack([original['f_'+key+'_stats'] for key in keys],1)
    torch.testing.assert_close(mod(refstats,gate),mod.fc(original['v_region']),rtol=1e-5,atol=1.e-6)
   stats.append(raw);gates.append(gate)
   audit.append(torch.stack([gate]+[(masks[key]*view).sum((1,2,3)) for key in keys]+[masks['boundary_kernel'].float(),masks['peritumor_kernel'].float()],1))
 x,g=torch.cat(stats),torch.cat(gates)
 assert torch.isfinite(x).all() and torch.isfinite(g).all()
 np.save(out/(k+'_region_checks.npy'),torch.cat(audit).numpy())
 return ids,(x,g)
def labels(k,ids):
 rows=list(csv.DictReader((root.parent/f'medmambaMAE/data/busbra/{k}.csv').open(encoding='utf-8-sig')))
 assert [r['image_id'] for r in rows]==list(ids)
 p=np.array([r['patient_id'] for r in rows]);c=Counter(p)
 y=np.array([int(r['label']) for r in rows]);w=np.array([1/c[t] for t in p])
 assert len(c)=={'train':744,'val':107}[k]
 return p,y,w/w.mean()
@torch.no_grad()
def predict(model,xx):
 model.eval();out=[]
 for i in range(0,len(xx[0]),32):out.append(model(*[x[i:i+32] for x in xx]).flatten())
 return torch.cat(out).cpu()
def work(s,name):
 start=time.time();print('BEGIN',s,name,time.ctime())
 out=root/'heads'/f'{name}_{s}';out.mkdir(parents=True,exist_ok=True)
 if (out/'DONE.json').exists():return
 torch.manual_seed(s);np.random.seed(s)
 mod=(Region() if name=='06' else Gate() if name=='07' else Stats(128,128,1,.4,statistics=('avg',) if name=='avg' else ('avg','max','std'))).to(dev)
 tr,x=dataset(s,'train',name,mod,out)
 va,xv=dataset(s,'val',name,mod,out)
 p,yt,wt=labels('train',tr);pv,yv,_=labels('val',va)
 assert not set(p)&set(pv)
 _,inv=np.unique(pv,return_inverse=True)
 truth=np.bincount(inv,weights=yv)/np.bincount(inv)
 assert np.isin(truth,[0,1]).all()
 y=torch.tensor(yt,dtype=torch.float32,device=dev)
 w=torch.tensor(wt,dtype=torch.float32,device=dev)
 params=[p for p in mod.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(params,lr=.001,weight_decay=1.e-4)
 if name=='07':
  mod.eval()
  with torch.no_grad():
   a,b=[t[:5] for t in x];z=mod(a,b)
   assert mod.att[~b].sum()==0
   torch.testing.assert_close(mod.att.sum(1),torch.ones(5,device=dev))
   torch.testing.assert_close(z,mod(a.flip(3),b.reshape(-1,32,32).flip(2).flatten(1)),atol=1.e-5,rtol=1.e-5)
 best=(-1.,-1e20)
 with (out/'history.jsonl').open('w') as hist:
  for epoch in range(1,51):
   mod.train();running=0.
   for ix in torch.randperm(len(y),device=dev).split(16):
    opt.zero_grad(set_to_none=True)
    score=mod(*[t[ix] for t in x]).flatten()
    loss=F.binary_cross_entropy_with_logits(score,y[ix],weight=w[ix])
    loss.backward()
    if epoch==1:assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in params)
    opt.step();running+=loss.item()*len(ix)
   assert math.isfinite(running)
   prob=predict(mod,xv).double().sigmoid().numpy()
   pred=np.bincount(inv,weights=prob)/np.bincount(inv)
   key=(float(roc_auc_score(truth,pred)),-float(log_loss(truth,pred)))
   rec=dict(epoch=epoch,loss=running/len(y),auroc=key[0],ce=-key[1],time=time.time()-start)
   print(json.dumps(rec),file=hist,flush=True)
   if key>best:
    best=key;epoch0=epoch
    torch.save(mod.state_dict(),out/'best.pt')
   if epoch==1 or not epoch%10:print(name,s,epoch,rec['time'])
 mod.load_state_dict(torch.load(out/'best.pt',map_location=dev,weights_only=True))
 for k in ('train','val','test','external'):
  ids,xx=(tr,x) if k=='train' else (va,xv) if k=='val' else dataset(s,k,name,mod,out)
  v=predict(mod,xx).numpy()
  assert np.isfinite(v).all()
  np.savez(out/(k+'.npz'),images=ids,score=v)
 (out/'DONE.json').write_text(json.dumps(dict(seed=s,method=name,validation=best[0],epoch=epoch0,params=sum(t.numel() for t in params),sha=sha(out/'best.pt'),sec=time.time()-start)))
 print('DONE',s,name,time.ctime())
if __name__=='__main__':
 for s in [17,7,27]:
  for name in sys.argv[1:]:work(s,name)
