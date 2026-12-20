"""目录约定及审计。实验仅在电脑本地创建新副本，旧检查点一律只读。"""
from pathlib import Path
import sys,json,os,csv,hashlib,time,random
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np
from collections import defaultdict,Counter
HERE=Path(__file__).resolve().parent
ARC=Path(os.environ.get('T15ARC',HERE.parent/'P0-P5_冻结主干与病灶感知汇聚'))
PREV=Path(os.environ.get('T16PREV',HERE.parent/'15_病灶特征保真与卷积特征保留实验'))
DATA=Path(os.environ.get('T16DATA',HERE.parents[1]/'ch5-verifiable'))
ORIG=ARC/'原工程依赖'
sys.path.extend([str(ORIG/'src'),str(ORIG/'regional')])
SEEDS=[17,7,27];KINDS=['R','A3'];SPLITS=['train','val','test','external']
CACHE=HERE/'cache';OUT=HERE/'results';SUM=HERE/'汇总表'
for f in (CACHE,OUT,SUM):f.mkdir(exist_ok=True)
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def tab(p,data):
    v=list(data);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(v[0]));writer.writeheader();writer.writerows(v)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.json.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(p)
def ref(k):
    return rows(ORIG/'reference'/(k+'.csv'))
def occs(k):
    return {x['image_id']:float(x['occupancy']) for x in rows(ORIG/'reference'/('auxiliary_masks.csv' if k=='external' else k+'_auxiliary_masks.csv'))}
def strata(k):
    cuts=js(ARC/'output'/'17'/'lock.json')['cuts'];a=occs(k)
    return np.array([['low','mid','high'][int(np.searchsorted(cuts,a[x['image_id']]))] for x in ref(k)])
def sampled(seed):
    # 固定一次随机视图采样。两套主干、三个损失、每次重复使用同一批患者和相同顺序。
    by=defaultdict(list)
    for i,r in enumerate(ref('train')):by[r['patient_id']].append(i)
    assert len(by)==744
    rng=random.Random(seed);ix=[rng.choice(by[p]) for p in sorted(by)];rng.shuffle(ix)
    return np.array(ix,dtype=int)
def origin(seed,kind):return ARC/'冻结权重'/f'{kind}_{seed}.pth'
def old(seed,split):
    p=ARC/'features'/f'{seed}_{split}.npz'
    assert sha(p)==js(p.with_suffix('.json'))['sha256']
    return np.load(p,allow_pickle=False)
def verify_model(seed,kind):
    cfg=js(ARC/'features'/f'weight_{seed}.json')
    assert sha(origin(seed,kind))==cfg['hashes'][kind]
    return cfg
def imdata(k):
    b=DATA/('ext-manifests' if k=='external' else 'main-manifests')
    return rows(b/(k+'.csv'))
def runpath(s,k):return OUT/f'{s}_{k}'
