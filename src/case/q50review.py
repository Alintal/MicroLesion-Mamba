import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
from input import *
from scipy.stats import spearmanr
birads=pd.read_csv(Path(__file__).resolve().parents[2]/'data/busbra/bus_data.csv').set_index('ID').BIRADS
print('cuts',q2)
allerr=[];lowerr=[]
for s in [17,7,27]:
 pp=np.load(f'origpars{s}.npz')
 for ds,tag,n in [('BUS-BRA','test',203),('BUSI','external',342)]:
  z=np.load(W/f'qc/{s}_{tag}/qc.npz')
  df=rd(V/f'fusion17/results/{s}/{tag}_predictions.csv')
  assert all(df.image==z['images'])
  g=np.load(G/(ds+'.npz'))
  occ=g['occ']
  assert all(df.label==g['y'])
  mask=occ<=q2
  assert mask.sum()==n
  score=((z['H'].astype('d')-pp['feature_mean'])/np.maximum(pp['feature_scale'],1.e-6))@pp['coefficient'].reshape(-1)+pp['intercept']
  err=np.abs(z["O_z14"].reshape(-1)-score.reshape(-1))
  print("low against saved original", np.max(abs(z["O_z14"].reshape(-1)-df.z14)[mask]));allerr.extend(err);lowerr.extend(err[mask])
  print(s,ds,mask.sum(),err.max(),err[mask].max(),np.max(abs(z['O_z14'].reshape(-1)-df.z14)))
  if ds=='BUS-BRA':
   b=np.asarray([float(birads[Path(x).stem]) for x in df.image])
   print('birads full',spearmanr(b,df.z14).correlation,'low',spearmanr(b[mask],score.reshape(-1)[mask]).correlation, 'malig',df[mask&(df.label==1)].patient.nunique())
print(len(allerr),max(allerr),len(lowerr),max(lowerr))
