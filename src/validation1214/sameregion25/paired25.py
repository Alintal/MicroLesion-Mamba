"""共同重抽同一队列的聚类单位，用带权的精确排序公式处理重复样本与并列。"""
from evaluate25 import *
from sklearn.metrics import roc_auc_score,average_precision_score
def contrasts():
    # 先看同一A3残差前后，再与原始主干比较，另保留进入模块前的起点差异。
    for q in QS:
        for i in STAGES:
            def key(t,kind):
                return modelkey('G' if kind=='gap' else q,i,t,kind)
            for a,b in [('Post','Pre'),('Post','R'),('Pre','R')]:
                for r in ['ring','fused','inside','gap']:
                    if r=='gap' and q!='O':continue
                    yield q,i,r,a,b,[(1,key(a,r)),(-1,key(b,r))]
                # 同维度探针，区分改进反映全图特征变化还是额外强化区域读出。
                yield q,i,'interaction',a,b,[(1,key(a,'inside')),(-1,key(a,'gap')),(-1,key(b,'inside')),(1,key(b,'gap'))]
            for a in SOURCES:
                yield q,i,'inside_vs_global',a,a,[(1,key(a,'inside')),(-1,key(a,'gap'))]
                yield q,i,'fused_vs_base',a,'base',[(1,key(a,'fused')),(-1,q+'.base')]
def bootmask(y,cid):
    ids,ind=np.unique(cid,return_inverse=True);n=len(ids)
    b=np.random.default_rng(20261215).multinomial(n,[1/n]*n,2000)
    w=b[:,ind].astype(float);tot=w@y
    keep=(tot>0)&(w.sum(1)>tot)
    return np.vstack([np.ones((1,len(y))),w[keep]])
def both(y,p,w):
    # 对每一阳性样本，计算低于它的阴性权重及高于/等于它的总权重。并列按半对或整组阈值处理。
    pos,neg=p[y==1],p[y==0];wp,wn=w[:,y==1],w[:,y==0]
    den=wp.sum(1)
    auc=(wp*(wn@((neg[:,None]<pos[None,:])+0.5*(neg[:,None]==pos[None,:])))).sum(1)/(den*wn.sum(1))
    pcount=wp@(pos[:,None]>=pos[None,:])
    count=pcount+wn@(neg[:,None]>=pos[None,:])
    ap=(wp*(pcount/count.clip(min=1))).sum(1)/den
    return np.column_stack((auc,ap))
def main():
    seal=js(E/'seal.json')
    for f,v in seal['pred'].items():assert sha(E/f)==v
    assert sha(E/'metrics.csv')==seal['metrics']
    stats={(r['source'],r['group'],r['model'],int(r['seed'])):r for r in rows(E/'metrics.csv')}
    out=[];bootchecks=0
    for k in SITES:
        ids,cid,y,area,src=cohorts(k)
        data={}
        for s in SEEDS:
            with np.load(E/f'{s}_{k}_scores.npz') as p:
                for n,t in zip(['ids','cluster','labels','area','source'],[ids,cid,y,area,src]):assert np.array_equal(t,p[n])
                data[s]={n:p[n] for n in p.files if '.' in n}
        for c in sorted(set(src)):
            for g,yy,cl,select in masks(c,y,cid,area,src):
                draws={};raw={}
                # 对最低占比组和内部总体患者做成组区间。其他范围完整列出逐次与平均值。
                do_ci=g in ('low','patient')
                if do_ci:w=bootmask(yy,cl)
                for m in data[17]:
                    raw[m]=np.array([[float(stats[c,g,m,s][j]) for j in metrics] for s in SEEDS])
                    if do_ci:
                        samples=[]
                        for ix,s in enumerate(SEEDS):
                            p=select(data[s][m]);a=both(yy,p,w)
                            assert np.allclose(a[0],raw[m][ix,:2],rtol=0,atol=1.e-10)
                            if m.startswith('O.2.') and s==17:
                                v=w[4];tt=np.repeat(np.arange(len(yy)),v.astype(int))
                                assert abs(a[4,0]-roc_auc_score(yy[tt],p[tt]))<1e-9
                                assert abs(a[4,1]-average_precision_score(yy[tt],p[tt]))<1e-9
                                bootchecks+=1
                            samples.append(a[1:])
                        draws[m]=np.mean(samples,0)
                for q,i,r,u,v,terms in contrasts():
                    delta=sum(a*raw[b] for a,b in terms)
                    rec=dict(source=c,group=g,n=len(yy),positive=sum(yy),Q=q,stage=i,mode=r,first=u,second=v,contrast=' '.join(('+' if a>0 else '-')+b for a,b in terms))
                    for j,indicator in enumerate(metrics):
                        z=delta[:,j]
                        rec.update({indicator:z.mean(),indicator+'_win':sum(z>1e-10),indicator+'_loss':sum(z< -1e-10),**{indicator+'_'+str(s):z[ix] for ix,s in enumerate(SEEDS)}})
                    ci=sum(a*draws[b] for a,b in terms) if do_ci else []
                    rec['valid']=len(ci)
                    for j,metric in enumerate(metrics[:2]):
                        rec[metric+'_lo'],rec[metric+'_hi']=np.quantile(ci[:,j],[.025,.975]) if do_ci else ('','')
                    out.append(rec)
                print(c,g,len(yy),'done',time.ctime())
    tab(E/'paired.csv',out)
    save(E/'paired_check.json',dict(sha=sha(E/'paired.csv'),code=sha(Path(__file__)),rows=len(out),checked_resamples=bootchecks))
    print('PASS',len(out),bootchecks)
if __name__=='__main__':main()
