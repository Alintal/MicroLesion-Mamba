"""追加探索：专用验证集校准权重，按患者交叉拟合校准门和阈值。禁止读取测试集结果调参。
O 原 A3 与 B4；R、A3 分别搭配已有同结构定位器，彼此不共享定位图。"""
from fusion17 import *
from scipy.special import logit
from sklearn.metrics import roc_auc_score
TAGS=['O','R','A3']
def matched(s,k,tag):
    if tag=='O':return inputs(s,k)
    p=CACHE/f'matched_{tag}_{s}_{k}.npz'
    assert sha(p)==js(p.with_suffix('.json'))['sha256']
    with old(s,k) as f,np.load(p,allow_pickle=False) as g:
        assert list(g['images'])==list(f['images'])==[r['image_id'] for r in ref(k)]
        d={j:f[j] for j in ['images','pid','y']}
        d['za']=f['zr' if tag=='R' else 'za'].astype('d')
        L=f[tag+'2D'].astype('d')
        d['post']=np.c_[L,L-g['postS'].astype('d')]
        d['q']=np.stack([np.log(g['area'].astype('d').clip(1e-10)),g['concentration'].astype('d')],axis=1)
    if k!='train':
        # 复用已锁定的独立定位器 + 对应的十四项贡献，通过两份未舍入概率精确还原其差值。
        folder=ORIG/'studies'/'compare1'/f'matched_{tag}_{s}'
        assert js(folder/'LOCK.json')['decoder']==js(p.with_suffix('.json'))['weight']
        def score(m):
            vals=rows(folder/k/m/'images.csv')
            j={r['image_id']:float(r['probability']) for r in vals}
            assert len(vals)==len(j)==len(d['images'])
            a=np.array([j[i] for i in d['images']])
            assert np.all((a>0)&(a<1))
            return logit(a)
        z=score(tag)
        assert np.max(abs(expit(z)-expit(d['za'])))<1.e-4
        d['zl']=2*(score(tag+'_L')-z)
    return d
def sample_weights(d):
    count=Counter(d['pid']);return np.array([1/count[p] for p in d['pid']])
def calibration_folds(v,s):
    ids,inv=np.unique(v['pid'],return_inverse=True)
    label=[]
    for person in ids:
        y=np.unique(v['y'][v['pid']==person]);assert len(y)==1;label.append(y[0])
    assert len(ids)==107
    fi=np.full(len(ids),-1)
    for i,(_,hold) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=s).split(ids,label)):fi[hold]=i
    assert min(fi)==0
    return fi[inv]
def gates(v,r):
    return {key:fit_gate(v,r,sample_weights(v),constant=key=='const',mix=True) for key in ['const','image']}
def readouts(d,r,g):
    # 删除十四项对照不重拟合门，仅去掉原有 0.5 zL。用同一组权重区分增量来源。
    a=d['za'];b=.5*d['zl']
    h={t:door(d['q'],f) for t,f in g.items()}
    y=a+h['image']*(r-a)
    return dict(base=a,orig=a+b,roi=r,half=(a+r)*.5+b,const=a+h['const']*(r-a)+b,image=y+b,no14=y),h
def calibrate(s,tag):
    d=matched(s,'train',tag);v=matched(s,'val',tag)
    assert set(d['pid']).isdisjoint(v['pid'])
    head=js(OUT/str(s)/'lock.json')['read']['post'] if tag=='O' else fit_read(d['post'],d['y'],sample_weights(d),s)
    r=predict(v['post'],head);fold=calibration_folds(v,s)
    z={};cv=[]
    for i in range(5):
        m=fold!=i
        train={k:x[m] for k,x in v.items()};held={k:x[~m] for k,x in v.items()}
        assert set(train['pid']).isdisjoint(held['pid'])
        g=gates(train,r[m]);cv.append(g)
        scores,_=readouts(held,r[~m],g)
        for key,x in scores.items():
            if key not in z:z[key]=np.full(len(r),np.nan)
            z[key][~m]=x
    assert all(np.isfinite(q).all() for q in z.values())
    obj=dict(head=head,calibration=gates(v,r),fold_gates=cv,seed=s,tag=tag,protocol=sha(HERE/'protocolB.txt'),
       code=sha(Path(__file__)),threshold={j:threshold(v,p) for j,p in z.items()},
       train_base_auc=roc_auc_score(d['y'],d['za']),val_base_auc=roc_auc_score(v['y'],v['za']))
    dest=OUT/str(s)/tag
    save(dest/'calibration.json',obj)
    tab(dest/'val_oof.csv',[dict(image_id=q,patient=v['pid'][i],label=int(v['y'][i]),fold=int(fold[i]),
           **{j:float(expit(p[i])) for j,p in z.items()}) for i,q in enumerate(v['images'])])
    print(s,tag,sha(dest/'calibration.json'),obj['calibration']['image']['theta'],time.ctime())
if __name__=='__main__':
    for s in SEEDS:
        for tag in TAGS:calibrate(s,tag)
