"""封存后才读取评价标签。评分以图像为单位，重复影像按患者或病灶整群配对。"""
from pathlib import Path
import sys,os
H=Path(__file__).parent.resolve()
sys.path.insert(0,str(Path(os.environ.get('ROOT17',H.parent/'17_冻结A3与Q的融合小试'))))
from paths16 import *
from metrics16 import binary_metrics,matrix
from scipy.special import expit
I=H/'incoming';D=H/'frozen';E=H/'evaluation';E.mkdir(exist_ok=True)
names={'R':'原始 ResNet-18','A3':'原 A3','B4':'原 B4'}
for tt,title in [('O','原 B4'),('R','同接口 R'),('A3','同接口 A3')]:
    for n,t in [('inside','病灶内部'),('globalref','病灶与全图参照'),('ring','病灶与邻域差')]:names[tt+'_'+n]=title+'＋'+t
keys=['auroc','ap','sensitivity','specificity','f1','accuracy','balanced_accuracy','tp','fp','tn','fn']
pairs=[('O_ring','B4'),('O_ring','R'),('O_ring','A3'),('O_ring','O_inside'),('O_ring','O_globalref'),('A3_ring','R_ring'),('O_ring','R_ring'),('A3','R'),('B4','A3'),('R_ring','R'),('A3_ring','A3'),('A3_ring','A3_globalref'),('R_ring','R_globalref')]
def locked():
    seal=js(D/'sealed.json'); assert sha(D/'lock.json')==seal['lock']
    for f,h in seal['hashes'].items():assert sha(D/f)==h
    info=js(D/'lock.json');meta=js(D/'source.json')
    assert info['sources']==sha(D/'source.json') and info['manifest']==sha(D/'inputs.csv')
    assert meta['labels']==sha(I/'labels_offline.csv') and meta['exclusions']==sha(D/'exclusions.json')
    assert sha(H/'protocol24.txt')==info['protocol'] and sha(H/'run24.py')==info['script'] and sha(H/'evaluate24.py')==info['stats']
    for f,h in meta['raw'].items():assert sha(H/'source'/f)==h
    data={r['image_id']:r for r in rows(I/'labels_offline.csv')}
    ids=[r['image_id'] for r in rows(D/'inputs.csv')];assert len(ids)==len(set(ids))==info['n']
    obj=[data[t] for t in ids]
    for r in obj:
        r['group']=['low','mid','high'][np.searchsorted(info['cuts'],float(r['occupancy']))] if r['occupancy'] else 'missing'
    scores={};thr={}
    for s in SEEDS:
        pred=rows(D/f'pred_{s}.csv');assert [r['image_id'] for r in pred]==ids
        thr[s]=info['models'][str(s)]['th']
        assert set(thr[s])==set(names)
        for t in names:scores[s,t]=np.array([float(r[t]) for r in pred])
        with np.load(D/f'raw_{s}.npz') as raw:
            for tag in ['A3','R','O']:
                core=raw['R' if tag=='R' else 'A3'].astype(float)+.5*raw[tag+'_14'].astype(float)
                if tag=='O':assert np.max(abs(expit(core)-scores[s,'B4']))<1e-10
                for rr in ['inside','globalref','ring']:
                    test=expit(core+.5*raw[tag+'_r_'+rr])
                    assert np.max(abs(test-scores[s,tag+'_'+rr]))<1e-10
    return obj,scores,thr
def blocks(obj,z):
    attr=lambda field:np.array([x[field] for x in obj])
    cohort=attr('dataset');st=attr('group');cl=attr('cluster');yy=attr('label').astype(int)
    first=attr('pure')=='1'
    for src in ['UCLM','OASBUD']:
        cand=cohort==src
        def group(code,m):
            idx=m&cand
            return src,code,cl[idx],yy[idx],{k:v[idx] for k,v in z.items()}
        yield group('all',cand)
        for g in ['low','mid','high']:yield group(g,st==g)
        if src=='UCLM':
            yield group('valid_grid',st!='missing')
            for name,idx in [('pure',first),('other',~first)]:
                yield group(name,idx)
                yield group(name+'_low',idx&(st=='low'))
        else:
            # 按同一病灶记录两视图平均；只做全体，不将标签混合的患者做恶性归并。
            ss=np.unique(cl[cand])
            ix=[np.flatnonzero(cand&(cl==p)) for p in ss]
            assert all(len(i)==2 and len(set(yy[i]))==1 for i in ix)
            yield src,'lesion',ss,np.array([yy[i[0]] for i in ix]),{k:np.array([v[i].mean() for i in ix]) for k,v in z.items()}
def clusters(y,cl):
    ids,g=np.unique(cl,return_inverse=True);u=len(ids)
    # 同一患者的良性与恶性视图可以共存，每次共同计入。无一类的重复不计算AUROC。
    sim=np.random.default_rng(20261215).multinomial(u,np.ones(u)/u,2000)
    pos=g[y==1];neg=g[y==0];a=sim[:,pos].astype(float);b=sim[:,neg].astype(float)
    tot=a.sum(1)*b.sum(1);valid=tot>0
    def calc(dd):
        vals=((a@dd)*b).sum(1)[valid]/tot[valid]
        lo,hi=np.quantile(vals,[.025,.975]) if len(vals) else (None,None)
        return dict(valid=int(valid.sum()),lo=lo,hi=hi)
    # 附加敏感性分析，所有图像总权重按簇均分；另去掉同一个体内的良恶性配对。
    w=1/np.bincount(g)[g];wt=np.outer(w[y==1],w[y==0])
    diff=pos[:,None]!=neg[None,:]
    return calc,wt,diff,ids
def average(nums):
    return float(np.mean(nums)) if all(n is not None for n in nums) else None
def main():
    obj,z,thr=locked();tab(E/'views.csv',obj)
    details=[];mean=[];counts=[];paired=[];rm=[];sw=[]
    for src,mode,cl,y,pr in blocks(obj,z):
        if len(y)==0:continue
        base=dict(source=src,group=mode,n=len(y),positive=int(y.sum()),cluster=len(set(cl)),cl_pos=len(set(cl[y==1])),cl_neg=len(set(cl[y==0])),mixed=len(set(cl[y==0])&set(cl[y==1])))
        counts.append(base)
        ok=len(np.unique(y))==2
        if ok:calc,wt,diff,units=clusters(y,cl)
        for rule in ['val','fixed']:
            res={};mats={};pred={}
            for t in names:
                for s in SEEDS:
                    score=pr[s,t];cut=thr[s][t] if rule=='val' else .5
                    r=binary_metrics(y,score,cut)
                    res[s,t]=r;pred[s,t]=score>=cut
                    if ok:
                        dd=matrix(y,score);mats[s,t]=dd
                        r['cluster_equal']=np.average(dd,weights=wt)
                        r['between_only']=dd[diff].mean() if diff.any() else None
                        assert abs(r['auroc']-dd.mean())<1.e-10
                    else:r.update(cluster_equal=None,between_only=None)
                    details.append(dict(base,method=t,title=names[t],seed=s,rule=rule,**{k:v for k,v in r.items() if k!='n'}))
                mean.append(dict(base,method=t,title=names[t],rule=rule,**{m:average([res[s,t][m] for s in SEEDS]) for m in keys+['cluster_equal','between_only']}))
            for j,u in pairs:
                for s in SEEDS:
                    a=pred[s,j];b=pred[s,u]
                    sw.append(dict(source=src,group=mode,method=j,ref=u,rule=rule,seed=s,gainTP=int((a&~b&(y==1)).sum()),lossTP=int((b&~a&(y==1)).sum()),gainFP=int((a&~b&(y==0)).sum()),lossFP=int((b&~a&(y==0)).sum())))
                if not ok or rule!='val':continue
                d={s:mats[s,j]-mats[s,u] for s in SEEDS}
                d['mean']=np.mean(list(d.values()),axis=0)
                for s,mat in d.items():
                    sel=SEEDS if s=='mean' else [s]
                    aux={}
                    for key in keys:
                        tmp=[]
                        for l in sel:
                            av,bv=res[l,j][key],res[l,u][key]
                            tmp.append(av-bv if av is not None and bv is not None else None)
                        aux['d_'+key]=average(tmp)
                    assert abs(aux['d_auroc']-mat.mean())<1.e-10
                    paired.append(dict(base,method=j,ref=u,seed=s,**aux,**calc(mat),equal_delta=np.average(mat,weights=wt),between_delta=mat[diff].mean() if diff.any() else None))
                if mode in ['all','low','lesion']:
                    for c in units:
                        sel=np.ix_(cl[y==1]!=c,cl[y==0]!=c)
                        rm.append(dict(source=src,group=mode,method=j,ref=u,omitted=c,**{'d_'+str(k):m[sel].mean() if m[sel].size else None for k,m in d.items()}))
    for name,data in [('metrics',details),('means',mean),('paired',paired),('switches',sw),('loo',rm),('counts',counts)]:
        tab(E/(name+'.csv'),data)
    print('verified',len(details),len(mean),len(paired),'comparisons',len(rm),'deletions')
    for a in mean:
        if a['group'] in ['all','low'] and a['rule']=='val' and a['method'] in ('O_ring','A3_ring','R_ring','R','A3','B4'):
            print(a['source'],a['group'],a['method'],*[round(a[k],4) for k in keys[:5]])
if __name__=='__main__':main()
