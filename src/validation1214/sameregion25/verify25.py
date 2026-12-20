"""独立复算主要对照，检查共享分数、抽样轴和边界像素敏感性。"""
from evaluate25 import *
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
def direct(d,head,t,kind):
    # 不调用 design/predict 进行二次核算。
    h=head[f'O.2.{t}.{kind}']
    a=d['O2_'+t+'L'].astype('d')
    b=d['O2_'+t+'S'].astype('d')
    if kind=='ring':a=np.column_stack([a,a-b])
    logits=((a-np.array(h['mean']))/np.array(h['scale']))@h['coef']+h['bias']
    return logits
def main():
    seal=js(E/'seal.json')
    assert seal['locked']==sha(U/'lock.json') and seal['metrics']==sha(E/'metrics.csv')
    table={(q['source'],q['group'],q['model'],int(q['seed'])):q for q in rows(E/'metrics.csv')}
    checked=0;errors=[];checked_scores=0;sensitivity=[]
    ids=[{r['patient_id'] for r in ref(k)} for k in ['train','val','test']]
    assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
    for s in SEEDS:
        head=js(U/f'{s}.json');assert head['train']==sha(Z/f'{s}_train.npz') and head['val']==sha(Z/f'{s}_val.npz')
        for k in SITES:
            d=pack(s,k);f=E/f'{s}_{k}_scores.npz';assert sha(f)==seal['pred'][f.name]
            with np.load(f) as old:
                assert list(old['ids'])==list(d['images'])
                y=old['labels'];src=old['source'];grp=old['area']
                for t in SOURCES:
                    z=direct(d,head['heads'],t,'ring')
                    zf=d['A3'].astype('d')+.5*d['O_z14'].astype('d')+.5*z
                    zr=zf if k not in SPLITS else d['replay_A3'].astype('d')+.5*d['replay_O_z14'].astype('d')+.5*z
                    for mode,logit in [('ring',z),('fused',zf)]:
                        m=f'O.2.{t}.{mode}'
                        delta=float(np.max(abs(expit(logit)-old[m])))
                        errors.append(delta);assert delta<1.e-10
                        checked_scores+=len(y)
                        for c in set(src):
                            for g in ['all','low','mid','high']:
                                mask=(src==c)&((grp==g) if g!='all' else True)
                                label=y[mask];p=expit(logit[mask])
                                r=table[c,g,m,s];cut=float(r['threshold']);pred=p>=cut
                                for j,v in zip(['auroc','ap'],[roc_auc_score(label,p),average_precision_score(label,p)]):
                                    assert abs(float(r[j])-v)<1.e-10
                                assert [int(r[b]) for b in ['tp','fp','fn','tn']]==[int(((label==cl)&(pred==a)).sum()) for cl,a in [(1,1),(0,1),(1,0),(0,0)]]
                                checked+=1
                                if k in SPLITS and mode=='fused':
                                    b=expit(zr[mask])
                                    sensitivity.append(dict(source=c,group=g,seed=s,model=m,delta_auc=roc_auc_score(label,b)-float(r['auroc']),delta_ap=average_precision_score(label,b)-float(r['ap']),changed=int((pred!=(b>=cut)).sum())))
    assert checked==360 and checked_scores==1737*3*6
    tab(E/'floating_point.csv',sensitivity)
    check=dict(verified_metrics=checked,verified_scores=checked_scores,unique_patients=[len(t) for t in ids],
               maxerr=max(errors),max_auc_shift=max(abs(r['delta_auc']) for r in sensitivity),max_ap_shift=max(abs(r['delta_ap']) for r in sensitivity),
               change_at_cut=max(r['changed'] for r in sensitivity),code=sha(Path(__file__)))
    print(check);save(E/'verification.json',check)
if __name__=='__main__':main()
