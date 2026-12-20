"""数据清点，不读取任何模型结果。"""
from pathlib import Path
import csv,io,zipfile,collections
from PIL import Image
import numpy as np
c=collections.Counter()
with zipfile.ZipFile('source/uclm.zip') as z:
 root=z.namelist()[0].rsplit('/',1)[0]+'/'
 items=list(csv.DictReader(io.StringIO(z.read(root+'INFO.csv').decode('utf-8-sig')),delimiter=';'))
 for row in items:
  im=Image.open(io.BytesIO(z.read(root+'masks/'+row['Image']))).convert('RGB')
  cols=im.getcolors(30000)
  c[(row['Label'],tuple(sorted(k for n,k in cols)))]+=1
 print('masks',len(c),str(c.most_common(9))[:500])
m=Path('source/OASBUD.mat')
if m.stat().st_size==296800010:
 import scipy.io as sio
 print(sio.whosmat(str(m)))
 x=sio.loadmat(str(m),squeeze_me=True,struct_as_record=False)
 for k,j in x.items():
  if not k.startswith('_'):
   print(k,j.shape,j.dtype);q=j.ravel()[0];print(q._fieldnames)
   for key in q._fieldnames:
    r=getattr(q,key);print(key,(r.shape,r.dtype,r.min(),r.max(),r.mean()) if isinstance(r,np.ndarray) else str(r)[:22])
   for key in q._fieldnames:
    if not isinstance(getattr(q,key),np.ndarray): print(key,len(set(getattr(v,key) for v in j.ravel())),collections.Counter(getattr(v,key) for v in j.ravel()).most_common(5))
