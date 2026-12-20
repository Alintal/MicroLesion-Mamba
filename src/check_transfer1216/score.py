"""冻结权重后的区域深度评分。先逐个锁定评分器与验证阈值，再独立评价测试队列。"""
import os,sys,csv,json,hashlib
from collections import Counter
from pathlib import Path
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
HOME=Path(__file__).resolve().parent
binary='--binary' in sys.argv
DATA=Path(os.getenv('BASE_ARCHIVE','private/archives'))
ROOT=DATA/'Mamba论文_两组跨主干迁移实验归档'
ARC=DATA/'Mamba论文_会后补充实验归档_1215/01_实验原件/1214_正式补充实验/P0-P5_冻结主干与病灶感知汇聚'
REF=ARC/'原工程依赖/reference'
FEAT=HOME/('features_binary' if binary else 'features')
OUT=HOME/('binary' if binary else 'primary')
OUT.mkdir(exist_ok=True)
groups={'U-Net':[17,7,27],'ConvNeur-M1':[17]}
names=['plain','A3','B4','CNN','Oring','CNN+r']
metrics=['AUROC','AP','sen','spe','F1','ACC','Brier','NB20']
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ids(rows,col):return np.array([r[col] for r in rows])
def avg(pid,y,p):
    # 先对单幅图执行sigmoid，再在患者内部取算术均值。
    u,inv,n=np.unique(pid,return_inverse=True,return_counts=True)
    m=lambda x:np.bincount(inv,weights=x)/n
    a=m(y);assert np.isin(a,[0,1]).all()
    return u,a.astype(int),{k:m(x) for k,x in p.items()}
def thres(y,p):
    t=np.unique(np.r_[0.,p,1.]);pos=p[:,None]>=t
    j=pos[y==1].mean(0)-pos[y==0].mean(0)
    return float(t[np.flatnonzero(j>=j.max()-1e-12)[0]])
def score(y,p,t):
    pos=p>=t; a=y==1; b=~a
    tp,fp,tn,fn=[int(x.sum()) for x in [a&pos,b&pos,b&~pos,a&~pos]]
    return dict(n=len(y),threshold=t,TP=tp,FP=fp,TN=tn,FN=fn,AUROC=roc_auc_score(y,p),AP=average_precision_score(y,p),
                sen=tp/(tp+fn),spe=tn/(tn+fp),F1=2*tp/(2*tp+fp+fn),ACC=(tp+tn)/len(y),Brier=np.mean((p-y)**2),
                NB20=((a&(p>=.2)).sum()-.25*(b&(p>=.2)).sum())/len(y))
def features(a,s,k):
    src=FEAT/a/str(s)/(k+'.npz');meta=load(src.with_suffix('.json'))
    m=REF/(k+'.csv');ref=read(m)
    assert meta['hash']==sha(src) and meta['manifest']==sha(m)
    assert meta['check']['gated_global']<1e-5
    if not binary:assert meta['check']['lesion']<1e-5
    with np.load(src,allow_pickle=False) as p:
        im=ids(ref,'image_id');pid=ids(ref,'patient_id');y=ids(ref,'label').astype(int)
        assert np.array_equal(im,p['image_id']) and len(set(im))==len(im)
        c=p['ring_mean'].astype('d');l=p['x'][:,:c.shape[1]].astype('d')
        x=np.c_[l,l-c]
        assert np.isfinite(x).all() and x.shape[1]==meta['dim']
        return im,pid,y,x,p['z'].astype('d'),int(p['fallback'].sum())
def runs():
    for a,seeds in groups.items():
        for s in seeds:
            old=ROOT/a/f'seed{s}'
            tags=['plain','U-A','U-B','U-C'] if a=='U-Net' else ['plain','A3','B4','CNN']
            out=OUT/a/str(s);out.mkdir(parents=True,exist_ok=True)
            yield a,s,old,tags,out
def replay(a,s,k,h,old,tags,out):
    im,pid,y,x,z,nfb=features(a,s,k)
    r=(x-np.array(h['mean']))/np.array(h['std'])@np.array(h['coef'])+h['intercept']
    p={};logits={};sources={}
    for name,tag in zip(names,tags):
        src=old/'逐例预测与测量/local'/f'{k}_{tag}_images.csv'
        rows=read(src);sources[src.name]=sha(src)
        ix={row['image_id']:row for row in rows}
        assert len(ix)==len(rows)==len(im) and set(ix)==set(im)
        rr=[ix[i] for i in im]
        assert np.array_equal(ids(rr,'label').astype(int),y)
        if k!='external':assert np.array_equal(ids(rr,'patient_id'),pid)
        p[name]=ids(rr,'probability').astype('d');logits[name]=ids(rr,'logit').astype('d')
        assert np.max(np.abs(expit(logits[name])-p[name]))<1e-6
    err=float(np.max(np.abs(logits['A3']-z)))
    print(a,s,k,'max z error vs archived logits',err,flush=True)
    assert err<.005
    # B4、CNN均是已完成两路融合的分数，禁止重复叠加整图分数。
    p['Oring']=expit(logits['B4']+.5*r);p['CNN+r']=expit(logits['CNN']+.5*r)
    save(out/(k+'_sources.json'),dict(ring_fallback=nfb,archived_logit_error=err,sha256=sources))
    write(out/(k+'_image.csv'),[dict(image_id=u,patient_id=pid[i],label=y[i],r=r[i],B4_logit=logits['B4'][i],CNN_logit=logits['CNN'][i],**{n:v[i] for n,v in p.items()}) for i,u in enumerate(im)])
    return im,pid,y,p
def lock():
    for a,s,old,tags,out in runs():
        im,pid,y,x,z,nfb=features(a,s,'train')
        counts=Counter(pid);assert len(im)==1303 and len(counts)==744
        w=np.array([1/counts[u] for u in pid])
        st=StandardScaler().fit(x,sample_weight=w)
        fit=LogisticRegression(C=.3,max_iter=2000,tol=1e-7,solver='lbfgs',random_state=s).fit(st.transform(x),y,sample_weight=w)
        assert fit.n_iter_[0]<2000
        h=dict(encoder=a,seed=s,features=x.shape[1],V='binary' if binary else 'coverage',n_iter=int(fit.n_iter_[0]),n_train=len(y),patients=len(counts),fallback=nfb,
            mean=st.mean_.tolist(),std=st.scale_.tolist(),coef=fit.coef_[0].tolist(),intercept=float(fit.intercept_[0]),C=.3,r_weight=.5)
        vi,vp,vy,pr=replay(a,s,'val',h,old,tags,out)
        u,lab,prob=avg(vp,vy,pr)
        assert len(u)==107 and not set(u)&set(pid)
        cut={k:thres(lab,v) for k,v in prob.items()}
        prev=load(old/'评价结果/local/locked_thresholds.json')
        for k,tag in zip(names,tags):
            assert abs(cut[k]-prev[tag])<1e-9,(a,s,k,cut[k],prev[tag])
            cut[k]=prev[tag]
        h['thresholds']=cut
        save(out/'locked_model.json',h)
def evaluate():
    ref=read(ROOT/'论文对应表/逐种子完整指标.csv')
    cuts=load(ARC/'output/17/lock.json')['cuts']
    allrows=[];scores={};old_count=0
    for a,s,old,tags,out in runs():
        h=load(out/'locked_model.json');t=h['thresholds']
        for k in ['test','external']:
            im,pid,y,p=replay(a,s,k,h,old,tags,out)
            if k=='test':
                u,lab,prob=avg(pid,y,p);assert len(u)==213 and lab.sum()==68
                assert not set(u)&set(ids(read(REF/'train.csv')+read(REF/'val.csv'),'patient_id'))
                write(out/'test_patient.csv',[dict(patient_id=v,label=lab[i],**{n:x[i] for n,x in prob.items()}) for i,v in enumerate(u)])
            else:
                u,lab,prob=im,y,p;assert len(u)==645 and lab.sum()==209
            scope='BRA_patient' if k=='test' else 'BUSI_image'
            # 真值面积仅在全部预测和阈值确定后，用于图像分层。
            oc={i['image_id']:float(i['occupancy']) for i in read(REF/('test_auxiliary_masks.csv' if k=='test' else 'auxiliary_masks.csv'))}
            strata=np.searchsorted(cuts,[oc[i] for i in im],side='left')
            sub=[(scope,lab,prob)]
            for j,key in enumerate(['low','mid','high']):
                ok=strata==j;sub.append((scope.split('_')[0]+'_'+key,y[ok],{n:v[ok] for n,v in p.items()}))
            matched=[list(row.values()) for row in ref if row['编码器']==a and int(row['种子'])==s and row['队列及单位'].startswith('BUS-BRA' if k=='test' else 'BUSI')]
            assert len(matched)==4
            for sc,yy,pp in sub:
                for j,n in enumerate(names):
                    row=score(yy,pp[n],t[n])
                    if sc==scope and j<4:
                        np.testing.assert_allclose([row[f] for f in ['n','AUROC','AP','sen','spe','F1','threshold','TP','FP','TN','FN']],np.array(matched[j][4:],float),rtol=0,atol=1e-10)
                        old_count+=1
                    allrows.append(dict(encoder=a,seed=s,scope=sc,model=n,**row))
                if sc==scope:
                    key=(a,sc)
                    if key in scores:assert np.array_equal(scores[key][0][0],u) and np.array_equal(scores[key][0][1],yy)
                    scores.setdefault(key,[]).append((u,yy,pp))
    assert old_count==32
    write(OUT/'metrics.csv',allrows)
    return allrows,scores
if __name__=='__main__':
    lock()
    allrows,scores=evaluate()
    print('reproduced 32 control rows')
