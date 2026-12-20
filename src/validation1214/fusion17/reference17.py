"""追加等维度参照与匹配主干对照。保持融合系数、监督、正则化及空间尺度不变。"""
from calibrate17 import *
from metrics16 import dataset,scopes,binary_metrics,boot_weights,matrix,interval
from evaluate17 import KP
def design(s,k,t):
    d=matched(s,k,t)
    with old(s,k) as f:G=f[('R' if t=='R' else 'A3')+'2G'].astype('d')
    L=d['post'][:,:128]
    return d,dict(inside=L,globalref=np.c_[L,L-G],ring=d['post'])
def scores(d,features,h):
    return {j:d['za']+.5*d['zl']+.5*predict(f,h[j]) for j,f in features.items()}
def train_all():
    for s in SEEDS:
        for t in TAGS:
            tr,x=design(s,'train',t);v,y=design(s,'val',t)
            read={j:fit_read(f,tr['y'],sample_weights(tr),s) for j,f in x.items()}
            thr={j:threshold(v,z) for j,z in scores(v,y,read).items()}
            save(OUT/str(s)/t/'reference.json',dict(read=read,threshold=thr,protocol=sha(HERE/'protocolC.txt'),source=sha(Path(__file__))))
    print('Locked all three heads on each of three routes for all repetitions',time.ctime())
def evaluate_all():
    stats=[];pair=[];rob=[]
    for s in SEEDS:
        dst=OUT/str(s)
        for k in ['test','external']:
            im,pid,y,st=dataset(k);pp={};th={}
            for t in TAGS:
                h=js(dst/t/'reference.json')
                assert h['protocol']==sha(HERE/'protocolC.txt') and h['source']==sha(Path(__file__))
                d,feats=design(s,k,t)
                for j,z in scores(d,feats,h['read']).items():
                    pp[t+'_'+j]=expit(z);th[t+'_'+j]=h['threshold'][j]
            # 原架构两条路径必须与第一阶段的分数逐图重合。
            oldrows=rows(dst/f'{k}_predictions.csv')
            for n,m in [('O_ring','Ring_half'),('O_inside','B4_roi')]:
                assert max(abs(pp[n]-np.array([float(i['p_'+m]) for i in oldrows])))<1e-8
            tab(dst/f'{k}_reference.csv',[dict(image=im[i],patient=pid[i],label=int(y[i]),group=st[i],
                    **{'p_'+a:float(v[i]) for a,v in pp.items()}) for i in range(len(y))])
            data=defaultdict(dict);ms={}
            for j,p in pp.items():
                for sc,ids,lab,pred in scopes(k,p):
                    data[sc][j]=ids,lab,pred
                    for rule,cut in [('patient_val',th[j]),('half',.5)]:
                        row=dict(seed=s,scope=sc,model=j,rule=rule,patients=len(set(ids)) if k!='external' else '',**binary_metrics(lab,pred,cut))
                        stats.append(row)
                        if rule=='patient_val':ms[sc,j]=row
            for sc in ['test.low','test.mid','test.high','test.patient','test.image','external.image','external.low']:
                if sc not in data:continue
                obj=data[sc];ids,lab,_=obj['R_ring'];a,b=boot_weights(lab,ids)
                m={j:matrix(lab,t[2]) for j,t in obj.items()}
                comp=[(t+'_ring',t+'_'+n) for t in TAGS for n in ('inside','globalref')]
                comp+=[(t+'_'+n,'R_'+n) for t in ['O','A3'] for n in ['inside','globalref','ring']]
                for j,u in comp:
                    diff=m[j]-m[u];lo,hi=interval(a,b,diff)
                    delta={'d_'+v:ms[sc,j][v]-ms[sc,u][v] for v in KP+['tp','fp','fn','tn']}
                    assert abs(delta['d_auroc']-diff.mean())<1.e-10
                    pair.append(dict(seed=s,scope=sc,model=j,reference=u,**delta,lo95=lo,hi95=hi))
                    if sc=='test.low':
                        for pp0 in np.unique(ids[lab==1]):
                            rob.append(dict(seed=s,model=j,reference=u,excluded=pp0,delta=diff[ids[lab==1]!=pp0].mean()))
        print('reviewed',s,time.ctime(),flush=True)
    tab(SUM/'metricsC.csv',stats);tab(SUM/'pairedC.csv',pair);tab(SUM/'leave_one_positive_patientC.csv',rob)
    avg=defaultdict(list)
    for r in stats:avg[r['scope'],r['model'],r['rule']].append(r)
    tab(SUM/'meansC.csv',[dict(scope=sc,model=m,rule=t,n=v[0]['n'],pos=v[0]['positives'],
                          **{k:np.mean([r[k] for r in v]) if all(r[k]!=None for r in v) else None for k in KP}) for (sc,m,t),v in avg.items()])
    save(OUT/'evaluationC.json',dict(sha256=sha(Path(__file__)),metrics=len(stats),paired=len(pair),date=time.ctime()))
if __name__=='__main__':train_all();evaluate_all()
