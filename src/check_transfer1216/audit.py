"""主分析使用最大约登指数。附加分析只在验证集按原编码器的检出人数确定阈值。"""
from score import *
from collections import defaultdict
def sample(out,split):
    f=read(out/(split+'_image.csv'))
    y=ids(f,'label').astype(int);p={k:ids(f,k).astype('d') for k in names}
    if split=='external':return ids(f,'image_id'),y,p
    return avg(ids(f,'patient_id'),y,p)
def matched_cut():
    # 固定检出人数。不看测试标签选择阈值，保留基线原阈值。
    for a,s,old,tags,out in runs():
        u,y,p=sample(out,'val');h=load(out/'locked_model.json')
        base=h['thresholds']['plain']
        need=int((p['plain'][y==1]>=base).sum())
        assert need>0
        t={k:float(np.sort(v[y==1])[-need]) for k,v in p.items()}
        t['plain']=base
        assert all((v[y==1]>=t[k]).sum()==need for k,v in p.items())
        save(out/'matched_thresholds.json',dict(validation_pos=int(y.sum()),target_tp=need,thresholds=t))
def boot(y,pp,a,sc):
    # 同一患者/图像和各次训练始终配对。AUROC由阳性-阴性对正确排序占比计算。
    rng=np.random.default_rng(12152026);n=int(y.sum());m=len(y)-n;rep=2000
    if sc=='BRA_patient':
        u=rng.multinomial(n,np.full(n,1/n),size=rep);v=rng.multinomial(m,np.full(m,1/m),size=rep)
    else:
        q=rng.multinomial(n+m,np.full(m+n,1/(m+n)),size=rep)
        u=q[:,:n];v=q[:,n:]
    u=u.astype('d');v=v.astype('d');den=u.sum(1)*v.sum(1)
    assert den.min()>0
    results={}
    for k in names:
        mm=[]
        for p in pp:
            dd=p[k][y==1,None]-p[k][y==0][None,:]
            z=(dd>0)+.5*(dd==0)
            np.testing.assert_allclose(z.mean(),roc_auc_score(y,p[k]))
            mm.append(z)
        m0=np.mean(mm,axis=0)
        results[k]=m0.mean(),((u@m0)*v).sum(1)/den
    for new,ref in [('Oring','B4'),('Oring','plain'),('Oring','CNN+r'),('CNN+r','CNN'),('A3','plain'),('B4','A3')]:
        c,b=results[new];d,f=results[ref]
        lo,hi=np.quantile(b-f,[.025,.975])
        yield dict(encoder=a,scope=sc,contrast=new+' minus '+ref,delta=c-d,lo=lo,hi=hi,repeats=len(pp),bootstrap=rep)
def run():
    matched_cut();rows=[];bs=[]
    for a,ss in groups.items():
        for sc,split in [('BRA_patient','test'),('BUSI_image','external')]:
            allp=[]
            for s in ss:
                folder=OUT/a/str(s);u,y,p=sample(folder,split)
                if allp:assert np.array_equal(id0,u) and np.array_equal(y0,y)
                id0,y0=u,y;allp.append(p)
                mt=load(folder/'matched_thresholds.json')
                for k in names:rows.append(dict(encoder=a,scope=sc,seed=s,model=k,val_tp=mt['target_tp'],val_pos=mt['validation_pos'],**score(y,p[k],mt['thresholds'][k])))
            bs.extend(boot(y,allp,a,sc))
    write(OUT/'matched.csv',rows);write(OUT/'paired.csv',bs)
    for file in ['metrics','matched']:
        tab=read(OUT/(file+'.csv'));d=defaultdict(list)
        for r in tab:d[(r['encoder'],r['scope'],r['model'])].append(r)
        summary=[]
        for (a,sc,k),rr in d.items():
            t=dict(encoder=a,scope=sc,model=k,repeats=len(rr),n=rr[0]['n'])
            for col in metrics:
                z=ids(rr,col).astype('d');t[col]=z.mean();t[col+'_sd']=z.std(ddof=1) if len(z)>1 else ''
            summary.append(t)
            if sc in ['BRA_patient','BUSI_image'] and k in ['plain','B4','Oring','CNN+r']:print(file,a,sc,k,' '.join('%.4f'%t[col] for col in metrics[:5]))
        write(OUT/(file+'_avg.csv'),summary)
if __name__=='__main__':run()
