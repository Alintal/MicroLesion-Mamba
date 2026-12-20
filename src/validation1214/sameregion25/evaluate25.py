"""在所有头和阈值锁定后读取评估标签，按原图顺序配对。"""
from fit25 import *
from utils.metrics import binary_metrics,aggregate_patients
ARCH24=Path(os.environ.get('DATA24',ROOT25.parent/'24_冻结方案跨数据集验证'))
BR=Path(os.environ.get('STUDY18',ROOT25.parent/'18_冻结融合外部独立复核'))
E=ROOT25/'evaluation';E.mkdir(exist_ok=True)
metrics=['auroc','ap','sensitivity','specificity','f1']
groups=['all','low','mid','high'];names=['BRA','BUSI','Br','UCLM','OASBUD']
def cohorts(k):
    if k in ['test','external']:
        z=ref(k);ids=[r['image_id'] for r in z];cl=[r['patient_id'] if k=='test' else r['image_id'] for r in z]
        group=strata(k);src=['BRA' if k=='test' else 'BUSI']*len(z)
    elif k=='Br':
        z=rows(BR/'evaluation/case_groups.csv');ids=[r['image'] for r in z];cl=ids
        group=[r['group'] for r in z];src=['Br']*len(z)
    else:
        z=rows(ARCH24/'evaluation/views.csv')
        assert js(ARCH24/'evaluation/verification.json')['checksums']['views.csv']==sha(ARCH24/'evaluation/views.csv')
        ids=[r['image_id'] for r in z];cl=[r['cluster'] for r in z]
        group=[r['group'] for r in z];src=[r['dataset'] for r in z]
    return np.array(ids),np.array(cl),np.array([int(r['label']) for r in z]),np.array(group),np.array(src)
def all_cases(k,s,heads):
    d=pack(s,k);ids,cid,y,area,src=cohorts(k)
    assert np.array_equal(ids,d['images'])
    p={j:expit(z) for j,z in scores(d,heads)}
    assert all(np.isfinite(v).all() for v in p.values())
    # 复算锁定版分数与既有对应预测的差异。以完全相同的区域评分项对比三路特征。
    if k in SPLITS:
        refdata=rows(OUT/str(s)/f'{k}_reference.csv')
        assert [v['image'] for v in refdata]==list(ids)
        old=np.array([float(v['p_O_ring']) for v in refdata])
    else:
        refdata=rows((BR if k=='Br' else ARCH24)/f'frozen/pred_{s}.csv')
        assert [v['image_id'] for v in refdata]==list(ids)
        old=np.array([float(v['O_ring']) for v in refdata])
    diff=float(np.max(np.abs(p['O.2.Post.fused']-old)));assert diff<1e-4
    # 全部组保持同一次复算的 zA、z14，既有值只做精度校验。
    return ids,cid,y,area,src,p,diff
def masks(c,y,pid,area,src):
    for g in groups:
        mask=(src==c)
        if g!='all':mask&=area==g
        yield g,y[mask],pid[mask],lambda p:p[mask]
    if c=='BRA':
        assert all(src=='BRA')
        a,ix=np.unique(pid,return_inverse=True)
        def agg(v):return np.bincount(ix,weights=v)/np.bincount(ix)
        assert set(agg(y))=={0,1} and len(a)==213
        yield 'patient',agg(y).astype(int),a,agg
def label_model(q):
    if q.endswith('.base'):return q.split('.')[0],0,'base','base'
    a,b,c,d=q.split('.');return a,int(b),c,d
def evaluate():
    locks=js(U/'lock.json')
    stats=[];checks=[];sm=defaultdict(list);pred_files={}
    old={(r['source'],r['group'],int(r['seed'])):r for r in rows(ARCH24/'comparison/seeds.csv') if r['method']=='O_ring'}
    for s in SEEDS:
        path=U/f'{s}.json';assert sha(path)==locks[str(s)]
        h=js(path)
        assert h['code']==sha(ROOT25/'fit25.py') and h['reader']==sha(HERE/'fusion17.py')
        for k in SITES:
            ids,pid,y,area,src,ps,e=all_cases(k,s,h['heads'])
            savep=E/f'{s}_{k}_scores.npz'
            np.savez_compressed(savep,ids=ids,cluster=pid,labels=y,area=area,source=src,**ps)
            pred_files[savep.name]=sha(savep)
            checks.append(dict(seed=s,split=k,diff=e))
            for c in sorted(set(src)):
                for g,yy,cl,select in masks(c,y,pid,area,src):
                    for m,p in ps.items():
                        info=binary_metrics(yy,select(p),h['thresholds'][m])
                        if m=='O.2.Post.fused' and g!='patient':
                            ctrl=old[c,g,s]
                            for j in metrics:assert abs(info[j]-float(ctrl[j]))<1.e-8,(s,c,g,j,info[j],ctrl[j])
                        v=dict(source=c,group=g,model=m,seed=s,clusters=len(set(cl)),positive_clusters=len(set(cl[yy==1])),**info)
                        stats.append(v);sm[c,g,m].append(v)
        print(s,len(stats),time.ctime())
    sums=[]
    for (c,g,m),a in sm.items():
        assert len(a)==3 and [r['seed'] for r in a]==SEEDS
        sums.append(dict(source=c,group=g,model=m,n=a[0]['n'],positive=a[0]['positives'],clusters=a[0]['clusters'],positive_clusters=a[0]['positive_clusters'],**{v:np.mean([r[v] for r in a]) for v in metrics+['tp','fp','fn','tn','accuracy','balanced_accuracy']}))
    tab(E/'metrics.csv',stats);tab(E/'means.csv',sums)
    save(E/'seal.json',dict(locked=sha(U/'lock.json'),code=sha(Path(__file__)),n=len(stats),means=sha(E/'means.csv'),metrics=sha(E/'metrics.csv'),pred=pred_files,checks=checks))
    print('PASS metrics',len(stats),'parity',max(v['diff'] for v in checks))
if __name__=='__main__':evaluate()
