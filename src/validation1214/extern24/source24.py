"""准备外部验证的输入清单。BUS-UCLM 使用原始图，OASBUD 使用整帧射频信号重建。"""
from pathlib import Path
import io,zipfile,hashlib,csv,os,sys,re
import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.signal import hilbert
from scipy.ndimage import zoom
H=Path(__file__).parent.resolve()
sys.path.insert(0,str(Path(os.environ.get('ROOT17',H.parent/'17_冻结A3与Q的融合小试'))))
from paths16 import *
S=H/'source';I=H/'incoming';D=H/'frozen'
for p in [I/'images',D]:p.mkdir(exist_ok=True,parents=True)
def h(b):return hashlib.sha256(b).hexdigest()
def bmode(x):
    # 深度轴的解析信号转换为压缩包络；保持近似物理纵横比，整帧处理，不读取轮廓。
    assert x.ndim==2 and x.shape[1]==510
    amp=np.abs(hilbert(x.astype(np.float32),axis=0))
    assert np.isfinite(amp).all() and amp.max()>0
    rel=np.maximum(amp/amp.max(),1e-7)
    v=np.clip(1+20*np.log10(rel)/50,0.,1.)
    height=round(x.shape[0]*(1540e3/80e6)/(38/510))
    # 对原始射频图进行采样，面积测量始终使用未经重采样的原始栅格。
    a=zoom(v,(height/x.shape[0],1.),order=1,mode='nearest')
    assert a.shape==(height,510)
    return np.rint(255*a).astype('u1')
def prepare():
    labels=[];seen_rf=defaultdict(list);masks={};normal=0
    with zipfile.ZipFile(S/'uclm.zip') as z:
        assert z.testzip() is None
        fn,=[q for q in z.namelist() if q.endswith('/INFO.csv')]
        root=fn.rsplit('/',1)[0]+'/'
        items=list(csv.DictReader(io.StringIO(z.read(fn).decode('utf-8-sig')),delimiter=';'))
        assert len(items)==len(set(r['Image'] for r in items))==683
        for r in items:
            fname=r['Image'];prefix=fname.split('_')[0];kind=r['Label']
            assert re.fullmatch(r'[A-Z]{4}_[0-9]+\.png',fname)
            mask=Image.open(io.BytesIO(z.read(root+'masks/'+fname))).convert('RGB')
            colors={c for n,c in mask.getcolors(16)}
            if kind=='Normal':
                assert colors=={(0,0,0)};normal+=1;continue
            assert kind in ['Malignant','Benign']
            y=int(kind=='Malignant')
            assert colors=={(0,0,0),(255,0,0) if y else (0,255,0)}
            raw=z.read(root+'images/'+fname)
            aligned=Image.open(io.BytesIO(raw)).size==mask.size
            roi=np.asarray(mask)[:,:,1-y]>0
            name='u_'+fname;(I/'images'/name).write_bytes(raw)
            if not 0<roi.mean()<1:raise ValueError(fname)
            clean=all(r[n].strip().lower()=='no' for n in ('Marks','Doppler','Combined'))
            labels.append(dict(image_id=name,dataset='UCLM',cluster=prefix,label=y,occupancy=float(roi.mean()) if aligned else '',pure=int(clean),marks=r['Marks'],doppler=r['Doppler'],combined=r['Combined'],view='-',maskhash=h(roi.tobytes())))
    assert len(labels)==264 and normal==419
    with (S/'OASBUD.mat').open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()=='e2b770a6ee2f06ebe480ed0962252100'
    data=loadmat(str(S/'OASBUD.mat'),squeeze_me=True,struct_as_record=False)['data']
    assert len(data)==100
    for i,b in enumerate(data,1):
        for n in [1,2]:
            a=getattr(b,'rf'+str(n));seen_rf[h(a.tobytes())].append((i,n))
    conflicts=[g for g in seen_rf.values() if len(g)>1]
    bad={i for g in conflicts for i,n in g};assert bad=={25,26}
    assert len(set(b.id for i,b in enumerate(data,1) if i not in bad))==98
    for i,b in enumerate(data,1):
        if i in bad:continue
        for n in [1,2]:
            sig=getattr(b,'rf'+str(n));m=getattr(b,'roi'+str(n))
            assert sig.shape==m.shape and set(np.unique(m))=={0,1}
            name=f'o_{i:03d}_{n}.png'
            Image.fromarray(bmode(sig)).save(I/'images'/name)
            labels.append(dict(image_id=name,dataset='OASBUD',cluster=f'lesion{i:03d}',label=int(getattr(b,'class')),occupancy=float(m.mean()),pure=1,marks='-',doppler='-',combined='-',view=n,maskhash=h((m>0).tobytes())))
    assert len(labels)==460
    # 根据解码亮度查重，输入文件夹里只存图像。标签表不交给推理函数。
    from mask_data import decoded_hash
    prev=Path(os.environ.get('STUDY18',H.parent/'18_冻结融合外部独立复核'))
    olds=[r for k in SPLITS for r in ref(k)]+rows(prev/'frozen/inputs.csv')
    sh0={r['file_sha256'] for r in olds};px0={r['pixel_sha256'] for r in olds}
    groups=defaultdict(list);record=[];drop=[]
    cuts=js(ARC/'output/17/lock.json')['cuts']
    for r in labels:
        n=r['image_id'];p=I/'images'/n
        val=dict(image_id=n,file_sha256=sha(p),pixel_sha256=decoded_hash(p))
        if val['file_sha256'] in sh0 or val['pixel_sha256'] in px0:drop.append([n,'other cohort']);continue
        groups[val['pixel_sha256']].append((val,r))
    for g in groups.values():
        g.sort(key=lambda q:q[0]['image_id'])
        conflict=len(set((r['dataset'],r['label'],int(np.searchsorted(cuts,r['occupancy'])) if r['occupancy']!='' else 3) for _,r in g))>1
        for j,(info,r) in enumerate(g):
            if j or conflict:drop.append([r['image_id'],'ambiguous' if conflict else 'duplicate of '+g[0][0]['image_id']])
            else:record.append(info)
    record.sort(key=lambda x:x['image_id'])
    tab(I/'labels_offline.csv',labels)
    tab(D/'inputs.csv',record)
    save(D/'exclusions.json',dict(normal=normal,RF_duplicates=conflicts,omitted_OASBUD_records=sorted(bad),previous_images=len(olds),drop=drop))
    obj=dict(raw={f:sha(S/f) for f in ['uclm.zip','OASBUD.mat','mdepend','zenodo']},protocol=sha(H/'protocol24.txt'),source=sha(Path(__file__)),inputs=sha(D/'inputs.csv'),labels=sha(I/'labels_offline.csv'),exclusions=sha(D/'exclusions.json'),images=len(record))
    save(D/'source.json',obj)
    print('manifest',len(record),'compared against',len(olds),'exact duplicates excluded',len(drop),drop[:6])
    for name in ['UCLM','OASBUD']:
        v=[x for x in labels if x['dataset']==name and x['image_id'] in {r['image_id'] for r in record}]
        for g in [None,0,1,2]:
            u=[x for x in v if g==None or (x['occupancy']!='' and np.searchsorted(cuts,x['occupancy'])==g)]
            print(name,g,len(u),sum(r['label'] for r in u),len(set(r['cluster'] for r in u)),len(set(r['cluster'] for r in u if r['label'])))
if __name__=='__main__':prepare()
