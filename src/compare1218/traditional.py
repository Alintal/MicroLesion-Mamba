import sys,os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'):os.environ[k]='1'
from audit import *
import logging,warnings
method=sys.argv[1]
if method=='04':
 from skimage.measure import regionprops_table
 def get_features(_,mask):
  props=regionprops_table(mask,properties=('area','area_bbox','area_convex','axis_major_length','axis_minor_length','eccentricity','feret_diameter_max','perimeter','solidity'))
  return [v[0] for v in props.values()]
else:
 import SimpleITK as sitk,radiomics
 from radiomics import featureextractor
 import guo05
 sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
 radiomics.setVerbosity(logging.ERROR)
 if method=='05':ex=guo05.extractor()
 elif method=='09':
  ex=featureextractor.RadiomicsFeatureExtractor(label=255,binWidth=25,kernelRadius=1,maskedKernel=True,additionalInfo=False)
  ex.enableAllImageTypes()
  print('PyRadiomics',radiomics.__version__,ex.enabledImagetypes)
 else:raise ValueError(method)
def features(x,mask,prep):
 if method=='04':
  return np.asarray(get_features(None,mask.astype('uint8')),dtype=float),None
 valid=(x!=0)
 valid=valid.any(0)[None,:]&valid.any(1)[:,None]
 gray=np.rint(np.clip(x*prep['std']+prep['mean'],0,1)*255).astype('uint8')
 core=mask.repeat(4,0).repeat(4,1)&valid
 assert core.any() and gray.shape==(256,256)
 if method=='05':return np.array(guo05.vector(ex,gray,core,valid,8,None)[0]),guo05.NAMES
 box=np.zeros_like(core);y,z=np.where(core)
 box[y.min():y.max()+1,z.min():z.max()+1]=True
 box &=valid
 assert (box[core]).all()
 image=sitk.GetImageFromArray(gray)
 def one(b):
  vals=ex.execute(image,sitk.GetImageFromArray(255*b.astype('uint8')))
  keys=sorted(k for k in vals if not k.startswith('diagnostics_'))
  return np.array([float(vals[k]) for k in keys]),keys
 a,keys=one(core);b,keys2=one(box)
 assert keys==keys2 and len(keys)>50
 return np.stack([a,b]),keys
def work(s,k,quick=False):
 p=W/'qc'/f'{s}_{k}'
 dest=W/'features'/method/f'{s}_{k}'
 dest.mkdir(parents=True,exist_ok=True)
 if (dest/'OK.json').exists():return
 if not (p/'verified.json').exists():raise RuntimeError('pending '+str(p))
 arr=V/f'aux16/cache/{k}_image.npy'
 info=read(arr.with_suffix('.json'))
 assert sha(arr)==info['digest']
 x=np.load(arr,mmap_mode='r')
 with np.load(p/'qc.npz') as g:mask=g['M'];ids=g['images']
 assert len(x)==len(ids)==len(mask)
 start=time.time()
 for i in range(0,len(ids),20):
  path=dest/f'{i:04d}.npz'
  if path.exists():continue
  out=[];errors={}
  for j in range(i,min(i+20,len(x))):
   try:
    a,cols=features(x[j],mask[j],info['prep'])
    if cols is not None:
     cp=dest/'names.json'
     if not cp.exists():cp.write_text(json.dumps(cols))
     assert cols==read(cp)
    if method!='09':assert np.isfinite(a).all()
    out.append(a)
   except Exception as exc:
    if quick or isinstance(exc,AssertionError):raise
    print('failure',s,k,j,repr(exc));out.append(None);errors[j]=repr(exc)
  sample=next(a for a in out if a is not None)
  feat=np.stack([a if a is not None else np.full_like(sample,np.nan) for a in out])
  print(method,s,k,i,feat.shape,'seconds',round(time.time()-start,1),'failed',len(errors),flush=True)
  if quick:return
  tmp=path.with_suffix('.tmp.npz')
  np.savez_compressed(tmp,images=ids[i:i+20],x=feat,errors=json.dumps(errors))
  tmp.replace(path)
 (dest/'OK.json').write_text(json.dumps(dict(n=len(ids),seconds=time.time()-start)))
if __name__=='__main__':
 if 'check' in sys.argv:work(17,'train',True)
 else:
  for s in [17,7,27]:
   for k in ['train','val','test','external']:work(s,k)
