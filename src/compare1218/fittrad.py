import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from audit import *
from collections import Counter
import csv,joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import expit
SEEDS=[17,7,27]
splits=['train','val','test','external']
def rows(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def info(k):
 r=rows(D/('busi' if k=='external' else 'busbra')/(k+'.csv'))
 return np.array([t['image_id'] for t in r]),np.array([t['patient_id'] for t in r]),np.array([int(t['label']) for t in r])
def baseline(s,k):
 d=W/'qc'/f'{s}_{k}'
 assert (d/'verified.json').is_file()
 with np.load(d/'qc.npz') as z:
  assert np.array_equal(info(k)[0],z['images'])
  a=z['A3'].astype(float);u=z['O_z14'].astype(float);b=a+.5*u
  l=z['O2_PostL'].astype(float);r=z['O2_PostS'].astype(float)
  h=read(B/f'03_分种子权重/seed{s}/区域分数参数/O/reference.json')['read']['ring']
  ring=((np.c_[l,l-r]-h['mean'])/h['scale'])@np.array(h['coef'])+h['bias']
  return dict(A3=a,B4=b,Oring=b+.5*ring,A3_ring=a+.5*ring),z['H'].astype(float)
def feats(m,s,k):
 d=W/'features'/m/f'{s}_{k}'
 assert (d/'OK.json').exists()
 ids=[];arr=[]
 for f in sorted(d.glob('[0-9][0-9][0-9][0-9].npz')):
  with np.load(f) as g:
   ids.extend(g['images']);arr.append(g['x'])
 assert np.array_equal(ids,info(k)[0])
 return np.concatenate(arr)
def group(pid,y,p):
 _,idx=np.unique(pid,return_inverse=True);n=np.bincount(idx)
 yy=np.bincount(idx,weights=y)/n;assert np.isin(yy,[0,1]).all()
 return yy.astype(int),np.bincount(idx,weights=p)/n
def run(m,s):
 out=W/'fitted'/m/str(s);out.mkdir(exist_ok=True,parents=True)
 ids,p,y=info('train')
 assert len(set(p))==744 and not set(p).intersection(info('val')[1]) and not set(p).intersection(info('test')[1])
 cnt=Counter(p);w=np.array([1/cnt[q] for q in p])
 base={};X={};pred={}
 for k in splits:
  base[k],H=baseline(s,k)
  x=feats(m,s,k)
  pred[k]=dict(base[k])
  if m=='04':X[k]=dict(Nine=x,Shape8=H[:,:8],H14=H)
  elif m=='05':X[k]=dict(In10=x[:,:10],InPeri19=x,H14=H)
  elif m=='09':
   assert read(W/'features'/m/f'{s}_{k}'/'names.json')==read(W/'features'/m/f'{s}_train'/'names.json')
   X[k]=dict(Contour=x[:,0],Box=x[:,1],H14=H)
 def train(x,sel,C,forest=False):
  xx=x[sel];yy=y[sel];ww=w[sel];mask=np.isfinite(xx)
  assert mask.any(1).all()
  good=np.all(mask,0)&(xx.std(0)>1.e-12)
  xx=xx[:,good]
  med=np.median(xx,axis=0)
  norm=StandardScaler().fit(xx,sample_weight=ww)
  clf=RandomForestClassifier(n_estimators=500,max_features='sqrt',random_state=s,n_jobs=1) if forest else LogisticRegression(C=C,tol=1.e-7,max_iter=2000,random_state=s)
  clf.fit(norm.transform(xx),yy,sample_weight=ww)
  if not forest:assert clf.n_iter_.max()<2000
  return good,med,norm,clf
 def score(f,x,forest=False):
  good,med,norm,clf=f
  v=x[:,good]
  assert np.isfinite(v).any(1).all()
  xx=norm.transform(np.where(np.isfinite(v),v,med))
  return clf.predict_proba(xx)[:,1] if forest else clf.decision_function(xx)
 for name,x in X['train'].items():
  choices=[(name,.3,False)]
  if m=='05' and name!='H14':choices.append(('RF_'+name,None,True))
  if m=='09' and name!='H14':
   people,idx=np.unique(p,return_inverse=True)
   labels=group(p,y,y)[0];cand={}
   for C in [.01,.1,1,10]:
    metrics=[]
    for i,j in StratifiedKFold(5,shuffle=True,random_state=s).split(people,labels):
     sel=np.isin(idx,i);val=~sel
     zz=score(train(x,sel,C),x[val])
     metrics.append(roc_auc_score(*group(p[val],y[val],expit(zz))))
    cand[C]=float(np.mean(metrics))
   choices.append(('CV_'+name,max(cand,key=cand.get),False))
   (out/(name+'_cv.json')).write_text(json.dumps(cand))
  for tag,C,forest in choices:
   fitted=train(x,slice(None),C,forest)
   joblib.dump(fitted,out/(tag+'.joblib'),compress=3)
   for k in splits[1:]:
    z=score(fitted,X[k][name],forest)
    if forest:pred[k][tag]=z
    else:
     pred[k]['only_'+tag]=z
     pred[k]['add_'+tag]=base[k]['A3']+.5*z
 for k in splits[1:]:np.savez(out/(k+'.npz'),images=info(k)[0],**pred[k])
 (out/'DONE.json').write_text(json.dumps({'seed':s,'method':m,'train':len(y)}))
 print('completed',m,s,flush=True)
if __name__=='__main__':
 for m in sys.argv[1:]:
  for s in SEEDS:
   if (W/'fitted'/m/str(s)/'DONE.json').exists():continue
   if all((W/'features'/m/f'{s}_{k}'/'OK.json').exists() for k in splits):run(m,s)
