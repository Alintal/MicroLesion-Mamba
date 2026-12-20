"""固定同一组区域与阈值规则。每个评分器单独用训练集拟合，不读取测试集结果。"""
import sys,os
from pathlib import Path
ROOT25=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('ROOT17',ROOT25.parent/'17_冻结A3与Q的融合小试'))))
from paths16 import *
from fusion17 import fit_read,predict,threshold,expit
Z=ROOT25/'frozen';U=ROOT25/'heads';U.mkdir(exist_ok=True)
QS=['O','R','A3'];SOURCES=['R','Pre','Post'];STAGES=[2,3]
SITES=['test','external','Br','new']
def pack(s,k):
    p=Z/f'{s}_{k}.npz';a=js(p.with_suffix('.json'))
    assert sha(p)==a['sha'] and sha(ROOT25/'protocol25.txt')==a['protocol']
    assert sha(ROOT25/'extract25.py')==a['source']
    with np.load(p,allow_pickle=False) as f:d={key:f[key] for key in f.files}
    if k in SPLITS:assert list(d['images'])==[r['image_id'] for r in ref(k)]
    return d
def dev(s,k):
    assert k in ['train','val']
    d=pack(s,k)
    d.update(pid=np.array([q['patient_id'] for q in ref(k)]),y=np.array([int(q['label']) for q in ref(k)]))
    return d
def variants():
    for i in STAGES:
        for t in SOURCES:
            yield 'G',i,t,'gap'
            for q in QS:
                for r in ['inside','ring']:yield q,i,t,r
def design(d,q,i,t,mode):
    if mode=='gap':return d[f'G{i}_{t}'].astype('d')
    key=f'{q}{i}_{t}';a=d[key+'L'].astype('d')
    return a if mode=='inside' else np.c_[a,a-d[key+'S'].astype('d')]
def modelkey(q,i,t,r):return f'{q}.{i}.{t}.{r}'
def base(d,q):
    return d['A3'].astype('d')+.5*d[q+'_z14'].astype('d')
def scores(d,heads):
    for q in QS:yield q+'.base',base(d,q)
    for q,i,t,r in variants():
        tag=modelkey(q,i,t,r)
        z=predict(design(d,q,i,t,r),heads[tag]);yield tag,z
        # 同一 Q 内整图分数、十四项与两个系数不变，只替换区域深度评分。
        if r=='ring':yield modelkey(q,i,t,'fused'),base(d,q)+.5*z
def fit(s):
    tr,v=dev(s,'train'),dev(s,'val')
    c=Counter(tr['pid']);w=np.array([1/c[p] for p in tr['pid']])
    assert len(c)==744 and len(set(v['pid']))==107 and set(c).isdisjoint(v['pid'])
    assert abs(w.sum()-744)<1.e-9
    heads={};err={}
    for q,i,t,r in variants():
        xx=design(tr,q,i,t,r);key=modelkey(q,i,t,r)
        assert xx.shape==(1303,(128 if i==2 else 256)*(2 if r=='ring' else 1))
        h=fit_read(xx,tr['y'],w,s)
        # 重放对照组已保存的头，防止微小浮点数差异改变既有成绩。
        if q in QS and i==2 and t==('R' if q=='R' else 'Post'):
            refh=js(OUT/str(s)/q/'reference.json')['read'][r]
            vx=design(v,q,i,t,r)
            err[key]=float(abs(expit(predict(vx,h))-expit(predict(vx,refh))).max())
            assert err[key]<.001,(key,err[key])
            h=refh
        heads[key]=h
    vp=dict(scores(v,heads))
    cut={name:threshold(v,z) for name,z in vp.items()}
    cut['O.2.Post.fused']=js(OUT/str(s)/'O/reference.json')['threshold']['ring']
    cut['O.base']=js(OUT/str(s)/'lock.json')['threshold']['B4']
    assert len(heads)==42 and len(cut)==63
    obj=dict(seed=s,heads=heads,validation_error=err,thresholds=cut,
      code=sha(Path(__file__)),protocol=sha(ROOT25/'protocol25.txt'),train=sha(Z/f'{s}_train.npz'),val=sha(Z/f'{s}_val.npz'),
      reader=sha(HERE/'fusion17.py'),created=time.ctime())
    save(U/f'{s}.json',obj)
    print('LOCK',s,len(heads),len(cut),max(err.values()),flush=True)
if __name__=='__main__':
    for s in SEEDS:fit(s)
    save(U/'lock.json',{str(s):sha(U/f'{s}.json') for s in SEEDS})
