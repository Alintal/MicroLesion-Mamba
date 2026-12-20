"""固定局部总分的交叉诊断。读同精度的原始逐图 logit，跨模型组合只用来区分两项贡献。"""
from paired25 import *
from scipy.special import logit
FORM=Path(os.environ.get('FORMAL14',ROOT25.parent/'2254_正式补充实验最终汇总'))
X=ROOT25/'gate_check';X.mkdir(exist_ok=True)
BB=['R','A0','A2','Gshare','C1','A3'];LOCAL=['none','R','O']
def process():
    req=js(E/'seal.json'); inp={}; out=[]; pairs=[]; parity=[]
    old={(r['split'],r['method'],int(r['seed']),r['unit'],r['stratum']):r for r in rows(FORM/'studies/report/all_metrics.csv') if r['scope']=='backbone'}
    for k,c in [('test','BRA'),('external','BUSI')]:
        ids,cid,y,g,src=cohorts(k); vals={}
        for s in SEEDS:
            fp=E/f'{s}_{k}_scores.npz';assert sha(fp)==req['pred'][fp.name]
            with np.load(fp) as p:
                assert np.array_equal(ids,p['ids']) and np.array_equal(y,p['labels'])
                d=pack(s,k)
                # 两组各自的定位图、取样权重和局部分数都只读一次，给六个整图项共用。
                addon={'none':np.zeros(len(ids))}
                for key,t in [('O','Post'),('R','R')]:
                    addon[key]=.5*(d[key+'_z14'].astype('d')+logit(p[f'{key}.2.{t}.ring']))
                    assert np.isfinite(addon[key]).all()
                z={}
                for b in BB:
                    rel=f'studies/main24/{b}_{s}/{k}/{b}/images.csv'
                    rr=rows(FORM/rel);inp[rel]=sha(FORM/rel)
                    assert [v['image_id'] for v in rr]==list(ids)
                    assert [int(v['label']) for v in rr]==list(y)
                    assert [v['stratum'] for v in rr]==list(g)
                    z[b]=np.array([float(v['logit']) for v in rr])
                    assert np.max(abs(expit(z[b])-[float(v['probability']) for v in rr]))<1e-6
                    for q in LOCAL:vals[s,b,q]=expit(z[b]+addon[q])
                for b,t in [('A3','O'),('R','R')]:
                    field='Post' if t=='O' else 'R'
                    fp32=expit(d[b].astype(float)+addon[t])
                    if b=='A3':assert np.max(abs(fp32-p['O.2.Post.fused']))<1e-8
                    for group in ['low','all']:
                        mask=g=='low' if group=='low' else np.ones(len(g),bool)
                        amp=vals[s,b,t][mask];v=fp32[mask]
                        parity.append(dict(source=c,seed=s,global_model=b,group=group,delta_auc=roc_auc_score(y[mask],amp)-roc_auc_score(y[mask],v),delta_ap=average_precision_score(y[mask],amp)-average_precision_score(y[mask],v)))
                np.savez_compressed(X/f'{k}_{s}.npz',ids=ids,y=y,cluster=cid,group=g,**{'z_'+j:v for j,v in z.items()},**{'local_'+j:v for j,v in addon.items()})
        for scope,yy,cl,select in masks(c,y,cid,g,src):
            w=bootmask(yy,cl);boot={};stats={}
            for b in BB:
                for q in LOCAL:
                    a=[]
                    for s in SEEDS:
                        score=select(vals[s,b,q])
                        res=binary_metrics(yy,score,0.5)
                        if q=='none':
                            ref=old[k,b,s,'patient' if scope=='patient' else 'image','all' if scope=='patient' else scope]
                            assert abs(float(ref['auroc'])-res['auroc'])<1e-7,(k,b,s,scope,res['auroc'],ref['auroc'])
                            assert abs(float(ref['ap'])-res['ap'])<1e-7
                        boot0=both(yy,score,w)
                        assert np.allclose(boot0[0],[res['auroc'],res['ap']],atol=1e-10,rtol=0)
                        if s==17 and scope=='low':
                            ix=np.repeat(np.arange(len(yy)),w[3].astype(int))
                            assert np.allclose(boot0[3],[roc_auc_score(yy[ix],score[ix]),average_precision_score(yy[ix],score[ix])])
                        a.append(boot0)
                        out.append(dict(source=c,scope=scope,model=b,local=q,seed=s,**res))
                    boot[b,q]=np.mean(a,axis=0)
                    stats[b,q]=np.stack([v[0] for v in a])
            def contrast(q,comp,other,terms):
                diff=sum(num*stats[m] for num,m in terms);draw=sum(num*boot[m] for num,m in terms)
                assert np.allclose(diff.mean(0),draw[0])
                r=dict(source=c,scope=scope,local=q,contrast=comp,ref=other,n=len(yy),pos=int(yy.sum()),valid=len(draw)-1)
                for j,met in enumerate(['auroc','ap']):
                    v=diff[:,j];lo,hi=np.quantile(draw[1:,j],[.025,.975])
                    r.update({met:float(v.mean()),met+'_win':int((v>1e-10).sum()),met+'_lo':lo,met+'_hi':hi,**{met+'_'+str(s):float(v[i]) for i,s in enumerate(SEEDS)}})
                pairs.append(r)
            for q in LOCAL:
                for b in BB[:-1]:
                    contrast(q,'A3_minus_other',b,[(1,('A3',q)),(-1,(b,q))])
                    if q!='none':contrast(q,'interaction',b,[(1,('A3',q)),(-1,(b,q)),(-1,('A3','none')),(1,(b,'none'))])
                if q!='none':
                    for b in BB:contrast(q,'add_local',b,[(1,(b,q)),(-1,(b,'none'))])
    tab(X/'metrics.csv',out);tab(X/'paired.csv',pairs);tab(X/'precision.csv',parity)
    save(X/'audit.json',dict(method=sha(Path(__file__)),plan=sha(ROOT25/'extension25.txt'),source=inp,rows=len(out),comparisons=len(pairs),files={f.name:sha(f) for f in X.glob('*') if f.suffix in ['.csv','.npz']}))
    print('verified',len(out),len(pairs))
    for r in pairs:
        if r['scope']=='low' and r['ref'] in ['Gshare','C1','R'] and r['contrast']=='A3_minus_other':
            print(r['source'],r['local'],r['ref'],*(round(r[k],4) for k in ['auroc','ap']),r['auroc_win'],r['ap_win'])
if __name__=='__main__':process()
