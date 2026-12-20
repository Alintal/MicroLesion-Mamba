"""Independent adaptation of Guo et al. QIMS 2023 Table S3, In vs In&Peri.
Only aligned 2-D images and *predicted* masks are required. No neural training.
"""
import argparse
import csv
import hashlib
import json
import logging
import platform
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import SimpleITK as sitk
import radiomics
from radiomics import featureextractor
import scipy
from scipy.ndimage import distance_transform_edt
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import joblib

# Feature names transcribed from the In&Peri row of supplementary Table S3.
INSIDE = """wavelet-HL_glrlm_RunLengthNonUniformity
wavelet-LH_ngtdm_Busyness
original_shape2D_Sphericity
wavelet-LL_glcm_Idmn
wavelet-HH_glcm_Imc2
wavelet-HH_firstorder_Maximum
wavelet-HL_ngtdm_Busyness
wavelet-HL_glszm_ZoneEntropy
wavelet-HL_glcm_InverseVariance
wavelet-LH_glcm_Imc1""".splitlines()
OUTSIDE = """wavelet-LH_glrlm_RunLengthNonUniformity
wavelet-LL_ngtdm_Busyness
wavelet-LL_firstorder_Range
original_ngtdm_Strength
wavelet-HL_gldm_DependenceEntropy
wavelet-LL_glcm_Idn
wavelet-HH_ngtdm_Busyness
wavelet-LH_ngtdm_Contrast
wavelet-LL_gldm_DependenceEntropy""".splitlines()
NAMES = ['in__'+n for n in INSIDE]+['peri__'+n for n in OUTSIDE]

def writecsv(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def extractor():
    radiomics.setVerbosity(logging.ERROR)
    ex=featureextractor.RadiomicsFeatureExtractor(
        binWidth=5, wavelet='coif1',level=1,normalize=False,additionalInfo=False,
        minimumROIDimensions=1, distances=[1])
    ex.disableAllImageTypes()
    for k in ('Original','Wavelet'):
        ex.enableImageTypeByName(k)
    ex.disableAllFeatures()
    for cls in ('shape2D','firstorder','glrlm','glcm','ngtdm','glszm','gldm'):
        ex.enableFeaturesByName(**{cls:sorted({n.split('_')[2] for n in INSIDE+OUTSIDE
                                              if n.split('_')[1]==cls})})
    return ex

def regions(mask, valid, width, spacing=None):
    """spacing in (y,x) mm, or use pixels when no physical calibration is available."""
    if not np.isfinite(width) or width<=0: raise ValueError('Invalid region width')
    if spacing is not None and not all(np.isfinite(x) and x>0 for x in spacing):
        raise ValueError('Missing or invalid pixel spacing')
    core=mask & valid
    if not core.any(): raise ValueError('Empty predicted core; do not silently drop this case')
    ring=(distance_transform_edt(~core,sampling=spacing)<=width)&(~core)&valid
    if np.any(core&ring): raise ValueError('Regions overlap')
    for name,r in [('core',core),('ring',ring)]:
        if not r.any() or min(np.ptp(i) for i in np.where(r))<1:
            raise ValueError('Degenerate '+name+'; check the predefined mask fallback')
    return core,ring

def vector(ex,gray,mask,valid,width,spacing):
    if not (gray.shape==valid.shape==mask.shape and gray.ndim==2):
        raise ValueError('Image, mask and valid field must be aligned 2D arrays')
    core,ring=regions(mask,valid,width,spacing)
    img=sitk.GetImageFromArray(gray.astype(np.float32))
    if spacing is not None: img.SetSpacing(tuple(reversed(spacing)))
    values=[]
    for roi,names in ((core,INSIDE),(ring,OUTSIDE)):
        m=sitk.GetImageFromArray(roi.astype(np.uint8))
        m.CopyInformation(img)
        result=ex.execute(img,m,label=1)
        missing=set(names)-set(result)
        if missing: raise ValueError('Missing PyRadiomics keys: '+str(sorted(missing)))
        values.extend(float(result[k]) for k in names)
    if not np.isfinite(values).all(): raise ValueError('Nonfinite radiomics features')
    return values,int(core.sum()),int(ring.sum())

def load_manifest(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    if not rows: raise ValueError('Empty manifest')
    ids=set()
    patients={}
    for r in rows:
        k=r['split']
        if k not in ('train','val','test','external'):raise ValueError('Unknown split')
        if r['label'] not in ('0','1'):raise ValueError('Labels must be 0 or 1')
        if not all(r.get(x,'').strip() for x in ('source','image_id','patient_id','image','pred_mask','valid')):
            raise ValueError('Missing manifest data')
        if r.get('mask_source')!='prediction': raise ValueError('Only predicted masks permitted')
        pair=(r['source'],r['image_id'])
        if pair in ids: raise ValueError('Repeated image ID')
        ids.add(pair)
        pat=(r['source'],r['patient_id'])
        if patients.setdefault(pat,k)!=k: raise ValueError('Patient leakage across splits')
    if len({r['source'] for r in rows if r['split']!='external'})!=1:
        raise ValueError('Use one internal cohort')
    if len({r['seed'] for r in rows})!=1:raise ValueError('Run each seed separately')
    return rows

def read_gray(path):
    with Image.open(path) as im:
        arr=np.array(im)
    if arr.ndim!=2 or arr.dtype!=np.uint8:
        raise ValueError('Expected an aligned 8-bit grayscale PNG')
    return arr

def read_mask(path):
    a=read_gray(path)
    if not (set(np.unique(a))<={0,1} or set(np.unique(a))<={0,255}):
        raise ValueError('Binary masks only')
    return a>0

def patient_scores(rows,probs):
    buckets={}
    for r,p in zip(rows,probs):
        pid=r['patient_id']
        label,x=buckets.setdefault(pid,(int(r['label']),[]))
        if label!=int(r['label']): raise ValueError('Inconsistent internal patient labels')
        x.append(p)
    return np.array([y for y,x in buckets.values()]),np.array([np.mean(x) for y,x in buckets.values()])

def model_fit(rows,X,out,seed):
    split=np.array([r['split'] for r in rows])
    tr,va=split=='train',split=='val'
    y=np.array([int(r['label']) for r in rows])
    if len(set(y[tr]))!=2 or len(set(y[va]))!=2:raise ValueError('Need both classes in training & validation')
    counts=Counter(r['patient_id'] for r in rows if r['split']=='train')
    weights=np.array([1/counts[r['patient_id']] for r in rows if r['split']=='train'])
    answers=[{k:r[k] for k in ('seed','source','split','image_id','patient_id','label')} for r in rows]
    summary={}
    for tag,n in [('In',10),('InPeri',19)]:
        scale=StandardScaler().fit(X[tr,:n],sample_weight=weights)
        transformed=scale.transform(X[:,:n])
        rf=RandomForestClassifier(n_estimators=500,max_features='sqrt',random_state=seed,n_jobs=1)
        rf.fit(transformed[tr],y[tr],sample_weight=weights)
        p=rf.predict_proba(transformed)[:,1]
        yt,pt=patient_scores([r for r in rows if r['split']=='val'],p[va])
        fpr,tpr,thr=roc_curve(yt,pt,drop_intermediate=False)
        ok=np.isfinite(thr)
        threshold=float(thr[ok][np.isclose((tpr-fpr)[ok],(tpr-fpr)[ok].max(),atol=1e-12,rtol=0)].min())
        result={'n_features':n,'trees':len(rf.estimators_),'val_threshold':threshold}
        for name in ['val','test']:
            ix=split==name
            if not ix.any(): continue
            lab,pr=patient_scores([r for r in rows if r['split']==name],p[ix])
            if len(set(lab))==2:
                result[name]={'patients':len(lab),'AUROC':float(roc_auc_score(lab,pr)),
                              'AP':float(average_precision_score(lab,pr))}
        for rec,value in zip(answers,p):
            rec['p_'+tag]=float(value)
        joblib.dump(dict(columns=NAMES[:n],scaler=scale,model=rf,threshold=threshold),
                    out/(tag+'.joblib'),compress=3)
        summary[tag]=result
    writecsv(out/'predictions.csv',answers)
    return summary

def example(folder):
    folder.mkdir(exist_ok=False)
    rng=np.random.default_rng(92)
    yy,xx=np.mgrid[:96,:96]
    sample=[]
    for i in range(24):
        dy,dx=rng.integers(-9,10,2)
        mask=((xx-48-dx)/rng.uniform(12,22))**2+((yy-48-dy)/rng.uniform(10,18))**2<=1
        valid=(xx>=4)&(xx<92)&(yy>=3)&(yy<93)
        img=np.clip(rng.normal(102,15,(96,96)) + rng.normal(-23,9)*mask,0,255).astype('uint8')
        img[~valid]=0
        names={}
        for field,x in [('image',img),('pred_mask',mask.astype('uint8')*255),('valid',valid.astype('uint8')*255)]:
            names[field]=f'sim_{i}_{field}.png'
            Image.fromarray(x).save(folder/names[field])
        sample.append(dict(seed=17,source='SIMULATED',image_id=f'img{i}',patient_id=f'p{i}',
                           split='train' if i<12 else 'val' if i<18 else 'test',
                           label=i%2,mask_source='prediction',**names))
    writecsv(folder/'manifest.csv',sample)
    return folder/'manifest.csv'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--demo',action='store_true')
    mode.add_argument('--manifest',type=Path)
    p.add_argument('--out',type=Path,required=True)
    scale=p.add_mutually_exclusive_group(required=True)
    scale.add_argument('--mm',type=float)
    scale.add_argument('--px',type=float)
    args=p.parse_args()
    if args.demo and args.mm is not None: p.error('Synthetic demo has no calibrated spacing; use --px 8')
    width=args.mm if args.mm is not None else args.px
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    f=example(out/'synthetic_inputs') if args.demo else args.manifest.resolve()
    rows=load_manifest(f)
    ex=extractor()
    table=[]
    hashes={}
    for r in rows:
        try:
            spacing=(float(r['mm_y']),float(r['mm_x'])) if args.mm is not None else None
            gray=read_gray(f.parent/r['image'])
            identity=(r['source'],r['image_id'])
            digest=hashlib.sha256(str(gray.shape).encode()+gray.tobytes()).hexdigest()
            if hashes.setdefault(digest,r['split'])!=r['split']:
                raise ValueError('Duplicated pixels across splits')
            z,c,b=vector(ex,gray,read_mask(f.parent/r['pred_mask']),read_mask(f.parent/r['valid']),width,spacing)
        except Exception as err:
            raise RuntimeError('Failed image '+r['image_id']+': '+str(err)) from err
        table.append(dict(source=identity[0],image_id=identity[1],n_in=c,n_peri=b,**dict(zip(NAMES,z))))
    writecsv(out/'features.csv',table)
    X=np.array([[r[n] for n in NAMES] for r in table])
    seed=int(rows[0]['seed'])
    result=model_fit(rows,X,out,seed)
    if args.demo:
        for tag in result:
            for split in ['val','test']: result[tag].pop(split,None)
    info=dict(synthetic=args.demo,method='Table S3 fixed features; no ICC or refitting selection',
              manifest_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
              package_versions=dict(python=platform.python_version(),radiomics=radiomics.__version__,
                                    numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
              seed=seed,rows=len(rows),width=width,unit='mm' if args.mm is not None else 'px',
              binWidth=5,wavelet='coif1',model=result)
    (out/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')
    print('PASS: {} images, 10 + 9 features, two 500-tree models; synthetic={}'.format(len(rows),args.demo))

if __name__=='__main__':
    main()
