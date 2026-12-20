"""验证集锁阈值，评估所有模型、读出和队列。配对 AUROC 用同一次患者重抽样估计。
内部图像分析保留患者内相关性；外部 BUSI 无患者标识，仅按图像计算。与历史实验不混用名称。
"""
from paths16 import *
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
from functools import lru_cache
from itertools import product
from utils.metrics import binary_metrics,aggregate_patients,select_youden_threshold
from pathlib import Path
READ=['global_head','region_head','half']
CONFIG=[(z,t) for z in ['R','A3','AG'] for t in (['F','G','U','Q'] if z!='AG' else ['G','U','Q'])]
KEYS=['auroc','ap','sensitivity','specificity','f1']
GVAL=KEYS+['tp','tn','fp','fn']
def folder(s,z,t):return OUT/f'{s}_{z}_{t}'
def dataset(k):
    r=ref(k)
    return (np.array([x['image_id'] for x in r]),np.array([x['patient_id'] for x in r]) if k!='external' else np.array([x['image_id'] for x in r]),np.array([int(x['label']) for x in r]),strata(k))
def get_rows(pid,y,p):
    return aggregate_patients([dict(patient_id=i,label=int(v),probability=float(q)) for i,v,q in zip(pid,y,p)])
def scopes(k,p):
    img,pid,y,area=dataset(k)
    if k!='external':
        a=get_rows(pid,y,p)
        yield k+'.patient',np.array([x['patient_id'] for x in a]),np.array([x['label'] for x in a]),np.array([x['probability'] for x in a])
    yield k+'.image',pid,y,p
    for group in ['low','mid','high']:
        sel=area==group
        yield k+'.'+group,pid[sel],y[sel],p[sel]
def boot_weights(y,pid,reps=2000):
    # 每一类的患者数不变，同一患者的多张图同进同出；单图患者退化为图像分层 bootstrap。
    assert not set(pid[y==1])&set(pid[y==0])
    rng=np.random.default_rng(20261214);w=[]
    for lab in (1,0):
        a,idx=np.unique(pid[y==lab],return_inverse=True);n=len(a)
        w.append(rng.multinomial(n,np.ones(n)/n,size=reps)[:,idx].astype('d'))
    return w
def matrix(y,p):
    hp=p[y==1,None];hn=p[None,y==0]
    return (hp>hn)+.5*(hp==hn)
def interval(a,b,x):
    dif=((a@x)*b).sum(1)/(a.sum(1)*b.sum(1))
    return np.quantile(dif,[.025,.975])
def pairs():
    for z in ['R','A3','AG']:
        for ctl in ['G','U']+(['F'] if z!='AG' else []):
            yield z+'-Q',z+'-'+ctl
    for t in 'FGUQ':
        yield 'A3-'+t,'R-'+t
        if t!='F':
            yield 'AG-'+t,'A3-'+t
            yield 'AG-'+t,'R-'+t
    yield 'A3-Q','R-F'
    yield 'AG-Q','R-F'
    yield 'AG-Q','A3-F'
def ci_batch(s,scope,obj,read,details,robust):
    pid,y,_=next(iter(obj.values()))
    a,b=boot_weights(y,pid);q={m:matrix(y,v[2]) for m,v in obj.items()}
    for m,n in pairs():
        x=q[m]-q[n];l,h=interval(a,b,x)
        gains={k:details[(s,scope,read,m)][k]-details[(s,scope,read,n)][k] for k in KEYS}
        assert abs(gains['auroc']-x.mean())<1.e-9
        if scope=='test.low':
            # 每次排除一名恶性患者的全部视图，检查单一患者能否翻转判断。
            for person in sorted(set(pid[y==1])):
                others=pid[y==1]!=person
                robust.append(dict(seed=s,scope=scope,read=read,first=m,second=n,omit=person,delta_auc=x[others].mean()))
        yield dict(seed=s,scope=scope,read=read,first=m,second=n,delta_auc=gains['auroc'],lo=l,hi=h,delta_ap=gains['ap'],delta_sen=gains['sensitivity'],delta_spe=gains['specificity'],delta_f1=gains['f1'])
def run():
    locks=js(OUT/'locks.json')
    assert len(locks)==33
    logs=[];summary=[];preds=[];robust=[];paired=[];index={};ss=defaultdict(list)
    for seed in SEEDS:
        for k in ['val','test','external']:
            block=defaultdict(dict)
            img,pat,y,st=dataset(k)
            for z,t in CONFIG:
                name=z+'-'+t;d=folder(seed,z,t)
                lock=js(d/'lock.json')
                assert sha(d/'lock.json')==locks[d.name]
                if k=='val':assert sha(d/'val.npz')==lock['val']
                else:
                    meta=js(d/(k+'.json'))
                    assert meta['time']>=lock['time'] and meta['lock']==locks[d.name] and meta['pred']==sha(d/(k+'.npz'))
                with np.load(d/(k+'.npz'),allow_pickle=False) as j:arr={k1:j[k1] for k1 in READ}
                assert np.allclose(arr['half'],(arr['global_head']+arr['region_head'])/2)
                preds.extend(dict(seed=seed,net=name,set=k,image_id=img[i],patient_id=pat[i] if k!='external' else '',label=y[i],stratum=st[i],**{v:arr[v][i] for v in READ}) for i in range(len(img)))
                for read in READ:
                    prob=expit(arr[read]);th=lock['thresholds'][read]
                    if k=='val':assert abs(th-select_youden_threshold(get_rows(pat,y,prob)))<1.e-9
                    for scope,ids,lbl,p in scopes(k,prob):
                        block[scope,read][name]=ids,lbl,p
                        for mode,cut in [('val',th),('fixed',.5)]:
                            g=binary_metrics(lbl,p,cut)
                            r=dict(seed=seed,scope=scope,read=read,net=name,threshold_rule=mode,**g)
                            logs.append(r);ss[(scope,read,name,mode)].append(r)
                            if mode=='val':index[seed,scope,read,name]=r
            for (scope,read),obj in block.items():
                if scope in ['test.low','external.low','test.patient','external.image']:
                    paired.extend(ci_batch(seed,scope,obj,read,index,robust))
            print('SCORED',seed,k,flush=True)
    for (scope,read,name,mode),v in ss.items():
        assert len(v)==3 and [x['seed'] for x in v]==SEEDS
        summary.append(dict(scope=scope,read=read,net=name,threshold_rule=mode,n=v[0]['n'],pos=v[0]['positives'],**{key:np.mean([r[key] for r in v]) for key in GVAL},**{key+'_sd':np.std([r[key] for r in v],ddof=1) for key in KEYS},**{f'auc_{j}':r['auroc'] for j,r in enumerate(v,1)}))
    tab(SUM/'02_三个重复均值与样本标准差.csv',summary)
    tab(SUM/'03_逐次五项指标与混淆矩阵.csv',logs)
    tab(SUM/'04_配对差与患者重抽样区间.csv',paired)
    tab(SUM/'05_最低组逐一移除恶性患者.csv',robust)
    tab(OUT/'all_logits.csv',preds)
    # 历史冻结对照的逐次结果须复现到 4 位，召回与误报必须逐次相同。
    rr=rows(next((PREV/'汇总表').glob('28_*')))
    chk=[]
    for a in rr:
        if a['队列']!='BUS-BRA 最低占比 图像' or a['阈值']!='各自验证集' or a['模型'] not in ('R0','P0','R2D','Y2D'):continue
        key={'R0':('global_head','R-F'),'P0':('global_head','A3-F'),'R2D':('region_head','R-F'),'Y2D':('region_head','A3-F')}[a['模型']]
        v=index[int(a['编号']),'test.low',*key]
        assert abs(float(a['AUROC'])-v['auroc'])<.00006 and abs(float(a['AP'])-v['ap'])<.00006
        assert int(a['TP'])==v['tp'] and int(a['TN'])==v['tn']
        chk.append(a['模型']+'_'+a['编号'])
    assert len(set(chk))==12
    save(OUT/'evaluation_check.json',dict(frozen_same_as_preceding=chk,num_predictions=len(preds),num_thresholds=len(locks)*3,nrows=len(logs),paired=len(paired),bootstrap_reps=2000))
    for x in summary:
        if x['scope']=='test.low' and x['threshold_rule']=='val':
            print(x['read'],x['net'],*[round(x[k],4) for k in KEYS])
if __name__=='__main__':run()
