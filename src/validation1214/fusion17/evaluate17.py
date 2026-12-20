"""独立读取锁定的头与阈值，在相同影像上比较。真实病灶像素只在这里用于离线分层。"""
from fusion17 import *
from metrics16 import dataset,scopes,binary_metrics,boot_weights,matrix,interval
from functools import lru_cache
KP=['auroc','ap','sensitivity','specificity','f1']
PAIRS=[('B4','R'),('A3','R'),('B4','A3'),('A3_roi','A3'),('B4_roi','B4'),('B4_roi','R'),('B4_roi','A3_roi'),
       ('Ring_half','B4_roi'),('Ring_half','B4'),('Ring_half','R'),('Ring_constant','Ring_half'),
       ('F','R'),('F','B4'),('F','A3'),('F','B4_roi'),('F','Ring_constant'),('F','Ring_half'),('F','F_no14'),('F','F_pre'),('F','R_plus'),
       ('F_mix','F'),('F_mix','R'),('F_mix','B4'),('F_pre','B4'),('F_pre','R'),('R_plus','R'),('R_plus','A3_roi')]
def evaluate():
    stats=[];pair=[];gsummary=[];rob=[]
    hashes={s:sha(OUT/str(s)/'lock.json') for s in SEEDS}
    for s in SEEDS:
        dst=OUT/str(s);h=js(dst/'lock.json')
        assert h['protocol_hash']==sha(HERE/'protocol.txt') and h['script_hash']==sha(HERE/'fusion17.py')
        prior=set()
        for k in SPLITS:
            d=inputs(s,k);im,pid,y,st=dataset(k)
            assert not (set(pid)&prior) or k=='external'
            prior.update(pid)
            z,extra=predict_all(d,h)
            if k=='val':assert all(abs(h['threshold'][j]-threshold(d,p))<1e-10 for j,p in z.items())
            if k=='train':continue
            pp={j:expit(p) for j,p in z.items()}
            tab(dst/f'{k}_predictions.csv',[dict(image=im[i],patient=pid[i],label=int(y[i]),group=st[i],
                    **{a:float(v[i]) for a,v in extra.items()},**{'p_'+a:float(v[i]) for a,v in pp.items()}) for i in range(len(y))])
            for group in ['low','mid','high','all']:
                ix=(st==group) if group!='all' else np.ones(len(y),bool)
                for name in ['g','g_mix','area_pred','concentration']:
                    v=extra[name][ix]
                    gsummary.append(dict(seed=s,scope=k+'.'+group,field=name,n=len(v),mean=v.mean(),sd=v.std(),median=np.median(v),p05=np.quantile(v,.05),p95=np.quantile(v,.95)))
            data=defaultdict(dict);ms={}
            for j,p in pp.items():
                for sc,ids,lab,pred in scopes(k,p):
                    data[sc][j]=ids,lab,pred
                    for rule,t in [('patient_val',h['threshold'][j]),('half',.5)]:
                        row=dict(seed=s,scope=sc,model=j,rule=rule,patients=len(set(ids)) if k!='external' else '',**binary_metrics(lab,pred,t))
                        stats.append(row)
                        if rule=='patient_val':ms[sc,j]=row
            for sc in ['test.low','test.mid','test.high','test.patient','test.image','external.image','external.low']:
                if sc not in data:continue
                obj=data[sc];ids,lab,_=obj['R']
                a,b=boot_weights(lab,ids)
                m={j:matrix(lab,t[2]) for j,t in obj.items()}
                for j,u in PAIRS:
                    diff=m[j]-m[u];lo,hi=interval(a,b,diff)
                    delta={'d_'+v:ms[sc,j][v]-ms[sc,u][v] for v in KP+['tp','fp','fn','tn']}
                    assert abs(delta['d_auroc']-diff.mean())<1.e-10
                    pair.append(dict(seed=s,scope=sc,model=j,reference=u,**delta,lo95=lo,hi95=hi))
                    if sc=='test.low':
                        for pp0 in np.unique(ids[lab==1]):
                            rob.append(dict(seed=s,model=j,reference=u,excluded=pp0,delta=diff[ids[lab==1]!=pp0].mean()))
        print('reviewed',s,time.ctime(),flush=True)
    tab(SUM/'metrics.csv',stats);tab(SUM/'paired.csv',pair);tab(SUM/'gates.csv',gsummary);tab(SUM/'leave_one_positive_patient.csv',rob)
    avg=defaultdict(list)
    for r in stats:avg[r['scope'],r['model'],r['rule']].append(r)
    tab(SUM/'means.csv',[dict(scope=sc,model=m,rule=t,n=v[0]['n'],pos=v[0]['positives'],
                          **{k:np.mean([r[k] for r in v]) if all(r[k]!=None for r in v) else None for k in KP}) for (sc,m,t),v in avg.items()])
    save(OUT/'evaluation.json',dict(locked=hashes,sha256=sha(Path(__file__)),metrics=len(stats),paired=len(pair),date=time.ctime()))
if __name__=='__main__':evaluate()
