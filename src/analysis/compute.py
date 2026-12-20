"""从本地逐图预测重建表内指标。保留历史 tab 编号，剔除非本章分组。"""
from info import *
from collections import defaultdict
if not __debug__: raise RuntimeError('需要开启输入一致性校验')
data=[]; samples=[]
repeats={17:'重复一',7:'重复二',27:'重复三'}
portable=os.getenv('CH5_EXPORT')
if portable:
 from export_scores import ScoreBundle
 bundle=ScoreBundle(portable,q2)
def ch(a,b):assert np.allclose(a,b,atol=1e-9,rtol=0,equal_nan=True),(name,s,np.max(abs(a-b)))
def pack(t,k,p,th=None):
 assert np.isfinite(p).all()
 store[t,k][s]=(np.asarray(p),th)
def align(r):
 u=r.set_index('image_id').loc[ids];assert len(u)==len(ids) and np.array_equal(u.label,y)
 return u
seeds=[17,7,27];bn='R S2 S3 S4 S24 S34 C1 A0 A2 Gshare A3'.split()
for src,name in names.items():
 store=defaultdict(dict);ext=src not in ['BRA','BUSI']
 for j,s in enumerate(seeds):
  v=D[(D.source==src)&(D.seed==s)].reset_index(drop=True)
  ids=v.image.to_numpy();y=v.label.to_numpy().astype(int);x=v.occupancy.to_numpy()
  cl=v.cluster.astype(str).to_numpy()
  assert v.image.is_unique and not v.cluster.isna().any()
  if j==0: ref=ids,y,x,cl
  else:assert all(np.array_equal(val,ref[i]) for i,val in enumerate((ids,y,x,cl)))
  if not ext:
   part='test' if src=='BRA' else 'external'
   a=rd(V/f'fusion17/results/{s}/{part}_predictions.csv')
   assert np.array_equal(ids,a.image) and np.array_equal(y,a.label)
   r=a.p_R.values
   z=np.load(W/f'fitted/04/{s}/{part}.npz')
   for typ,methods in [('04',['Nine']),('05',['In10','InPeri19']),('09',['Contour','Box']),('04',['H14'])]:
    h=np.load(W/f'fitted/{typ}/{s}/{part}.npz')
    assert np.array_equal(ids,h['images'])
    for key in ['A3','B4','Oring','A3_ring','add_H14']:ch(h[key],z[key])
    for m in methods:
     ch(h['add_'+m],z['A3']+.5*h['only_'+m])
     pack('56',m,expit(h['add_'+m]))
   h=np.load(W/f'encoder/{s}_{part}.npz')
   assert np.array_equal(ids,h['images'])
   for m in ['CBAM','CA','A1','AFF','A3']:pack('54',m,expit(h[m].astype(float)))
   for m in bn:
    l=L[(L.队列==name)&(L.模型==m)&(L.训练标识==s)]
    assert len(l)==1
    f1=align(rd(A/l.原预测文件.iloc[0]))
    pack('55',m,f1.probability.values)
   pack('58','B4',expit(z['B4']))
   for num,m in [('10','SUA-Net'),('07','ABMIL'),('06','BAA-LEL')]:
    h=np.load(W/'heads'/f'{num}_{s}'/(part+'.npz'))
    assert np.array_equal(ids,h['images'])
    pack('58',m,expit(z['B4']+.5*h['score'].astype(float)))
   pack('58','Oring',expit(z['Oring']))
   for enc in ['U-Net','ConvNeur-M1']:
    if enc!='U-Net' and s!=17:continue
    f2=align(rd(P/enc/str(s)/(part+'_image.csv')))
    for m in ['plain','A3','B4','Oring']:
     t=M[(M.encoder==enc)&(M.seed==s)&(M.model==m)].threshold.unique()
     assert len(t)==1
     pack(enc,m,f2[m].values,t[0])
  else:
   fold='validate18' if src=='Br' else 'extern24'
   r=rd(V/f'{fold}/frozen/pred_{s}.csv').set_index('image_id').loc[ids,'R'].values
  for m in ['R','A3','B4','O_ring']:
   t=S[(S.source==src)&(S.method==m)&(S.seed==s)].threshold.unique()
   assert len(t)==1
   pack('53',m,r if m=='R' else v[m].values,t[0])
 print(name,'loaded',flush=True)
 mask=x<=q2
 yy=y[mask]
 assert set(yy)=={0,1}
 samples.append([name,'q50',len(yy),int(yy.sum()),len(set(cl[mask])),len(set(cl[mask & (y==1)]))])
 for (t,k),arr in store.items():
  for seed,(probs,th) in arr.items():
   if portable:bundle.add(name,t,k,repeats[seed],probs,th,x,y,cl)
   u=probs[mask]
   vals=[roc_auc_score(yy,u),average_precision_score(yy,u),None,None,None]
   if th is not None:
    assert np.isfinite(th)
    b=u>=th
    vals[2:]=[b[yy==1].mean(),(~b[yy==0]).mean(),2*sum(b*yy)/(sum(b)+sum(yy))]
   data.append([name,'q50',t,k,repeats[seed],*vals])
dest=Path(os.getenv('CH5_OUTPUT','runs/recomputed'))
dest.mkdir(parents=True,exist_ok=False)
pd.DataFrame(data,columns='dataset gr tab model 重复实验 auc ap sen spe f1'.split()).to_csv(dest/'data.csv',index=False)
pd.DataFrame(samples,columns='dataset gr N pos n cpos'.split()).to_csv(dest/'samples.csv',index=False)
if portable:bundle.finish()
print(dest,len(data))
