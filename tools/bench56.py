# coding: utf-8
import sys,os,time,json,warnings,hashlib,csv,logging
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
mode=sys.argv[1]

import numpy as np
W=Path('src/compare1218')
V=Path('src/validation1214')
G=W/'04_跨数据集验证与归因'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
sys.path.insert(0,str(W))
if mode=='rad':
 import SimpleITK as sitk, radiomics,guo05,skimage
 from radiomics import featureextractor
 from skimage.measure import regionprops_table
 sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
 radiomics.setVerbosity(logging.ERROR)
 warnings.filterwarnings('ignore')
 ex=guo05.extractor()
 ex10=guo05.extractor()
 ex10.disableAllFeatures()
 for cls in sorted(set(k.split('_')[1] for k in guo05.INSIDE)):
  ex10.enableFeaturesByName(**{cls:sorted({n.split('_')[2] for n in guo05.INSIDE if n.split('_')[1]==cls})})
 mx=featureextractor.RadiomicsFeatureExtractor(label=255,binWidth=25,kernelRadius=1,maskedKernel=True,additionalInfo=False)
 mx.enableAllImageTypes();mx.enableImageTypeByName('LBP2D',enabled=False)
 src=(W/'traditional.py').read_text(encoding='utf8')
 import textwrap
 exec(textwrap.dedent(src[src.index(' def get_features'):src.index('\nelse:')]))
 def radiomethod(k,x,m,p):
  if k=='Nine':return np.asarray(get_features(None,m.astype('uint8')),dtype=float)
  valid=x!=0;valid=valid.any(0)[None,:]&valid.any(1)[:,None]
  gray=np.rint(np.clip(x*p['std']+p['mean'],0,1)*255).astype('uint8')
  core=m.repeat(4,0).repeat(4,1)&valid
  if k=='InPeri19':return np.array(guo05.vector(ex,gray,core,valid,8,None)[0])
  if k=='In10':
   img=sitk.GetImageFromArray(gray.astype(np.float32))
   roi=sitk.GetImageFromArray(core.astype(np.uint8));roi.CopyInformation(img)
   vals=ex10.execute(img,roi,label=1)
   return np.array([float(vals[f]) for f in guo05.INSIDE])
  if k=='Box':
   box=np.zeros_like(core);y,z=np.where(core)
   box[y.min():y.max()+1,z.min():z.max()+1]=True
   core=box & valid
  image=sitk.GetImageFromArray(gray)
  vals=mx.execute(image,sitk.GetImageFromArray(255*core.astype('uint8')))
  keys=sorted(f for f in vals if not f.startswith('diagnostics_'))
  assert keys==mskeys,(len(keys),len(mskeys),list(set(mskeys)-set(keys))[:2])
  return np.array([float(vals[f]) for f in keys])
 targets=['Nine','In10','InPeri19','Contour','Box']
 calc=radiomethod
 print('versions',np.__version__,skimage.__version__,radiomics.__version__,sitk.Version_VersionString(),flush=True)
else:
 import torch, math
 from torch.nn import functional as F
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 src=(V/'regional/local_morphology.py').read_text(encoding='utf8')
 exec(src[src.index('def image_fields'):src.index('def grid')])
 exec('class Extract:\n'+src[src.index('    @staticmethod\n    def from_mask'):src.index('    def score(')])
 torch.set_grad_enabled(False)
 def calc(k,x,m,p):
  gray,valid=image_fields(torch.from_numpy(x)[None,None])
  return Extract.from_mask(torch.from_numpy(m)[None,None].float(),gray,valid).numpy().reshape(-1)
 targets=['H14']
 print('versions',np.__version__,torch.__version__,flush=True)
def case(part,s,j):
 z=np.load(W/f'qc/{s}_{part}/qc.npz')
 return z['M'][j],z['H'][j],z['images'][j]
def archive(part,s,j,cat):
 z=np.load(W/f'features/{cat}/{s}_{part}/{j//20*20:04}.npz')
 assert z['images'][j%20]==ident
 return z['x'][j%20]
q=read(V/'extern24/frozen/lock.json')['cuts'][1]
cases=[]
for part,name in [('test','BUS-BRA'),('external','BUSI')]:
 arr=V/f'aux16/cache/{part}_image.npy'
 meta=read(arr.with_suffix('.json'))
 assert hashlib.sha256(arr.read_bytes()).hexdigest()==meta['digest']
 x=np.load(arr,mmap_mode='r')
 v=np.load(G/(name+'.npz'))
 ids=np.flatnonzero(v['occ']<=q)
 assert len(ids)==(203 if part=='test' else 342)
 with (Path('private/逐图复算输入.csv')).open(encoding='utf-8-sig') as f:
  check=[row for row in csv.DictReader(f) if row['source']==('BRA' if part=='test' else 'BUSI') and int(row['seed'])==17]
 chosen=np.random.default_rng(20261219).choice(ids,30,replace=False)
 for i,j in enumerate(chosen):
  s=[17,7,27][i%3]
  m,H,ident=case(part,s,j)
  assert check[j]['image']==ident and abs(float(check[j]['occupancy'])-v['occ'][j])<1.e-12
  expected={'H14':H}
  if mode=='rad':
   mskeys=read(W/f'features/09/{s}_{part}/names.json')
   u=archive(part,s,j,'05');co,bo=archive(part,s,j,'09')
   expected.update(Nine=archive(part,s,j,'04'),In10=u[:10],InPeri19=u,Contour=co,Box=bo)
  cases.append((name,s,j,x[j].copy(),m,meta['prep'],expected))
print('loaded',len(cases),flush=True)
rng=np.random.default_rng(77117)
for k in targets:
 for c in cases[:2]:
  l=calc(k,*c[3:6]);r=c[6][k];print(k,len(l),np.nanmax(abs(l-r)),np.allclose(l,r,rtol=1.e-4,atol=1.e-5,equal_nan=True),flush=True)
with open(mode+'_timing.csv','w',encoding='utf8',newline='') as f:
 w=csv.writer(f);w.writerow(['pass','dataset','seed','idx','method','dim','ms','maxabs','ok','mismatched'])
 for dr in range(2):
  for nn,ix in enumerate(rng.permutation(len(cases))):
   name,s,j,a,m,pr,refs=cases[ix]
   for k in rng.permutation(targets):
    start=time.perf_counter_ns()
    b=calc(k,a,m,pr)
    took=(time.perf_counter_ns()-start)*1e-6
    r=refs[k]
    same=np.isclose(b,r,rtol=1e-4,atol=1e-5,equal_nan=True)
    w.writerow([dr+1,name,s,j,k,len(b),took,np.nanmax(np.abs(b-r)),int(same.all()),int((~same).sum())])
   f.flush()
   if nn%10==9:print('pass',dr+1,nn+1,flush=True)
