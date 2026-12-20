"""独立的事后取样诊断；这些结果绝不写入原模型预测或外部验证表。"""
from run24 import *
from diagnostic24 import projections,locked,clusters,matrix,post
from sklearn.metrics import average_precision_score
@torch.no_grad()
def probe():
    obj,z,th=locked()
    truth=projections(obj)
    valid=np.isfinite(truth).all((1,2));assert valid.sum()==455
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':
        # 仅在自检时启用 autograd 以运行算子梯度校验，预测继续使用 no_grad。
        with torch.enable_grad():scan16.validate()
        scan16.activate(True)
    prep=ImagePreprocessor(PreprocessConfig(**js(ARC/'features'/'weight_17.json')['prep']))
    arr=np.stack([prep(I/'images'/r['image_id'])[0].numpy() for r in obj])
    pr={};detail=[];check=[]
    for s in SEEDS:
        model=Freeze(s,dev)
        with np.load(D/f'raw_{s}.npz') as old:
            a=old['A3'].astype('d');orig14=old['O_14'].astype('d');origr=old['O_r_ring'].astype('d')
            qm=old['O_Q']
        ans=defaultdict(list)
        for i in range(0,len(arr),6):
            x=torch.from_numpy(arr[i:i+6].copy()).unsqueeze(1).expand(-1,3,-1,-1).contiguous().to(dev)
            gray,v=image_fields(x);model.memo.clear()
            score=model.nets['A3'](x).flatten()
            ans['a'].append(score.cpu().numpy())
            f2=model.memo['A32']
            for tag,q0 in [('measured',qm),('manual',np.nan_to_num(truth,nan=0.))]:
                q=torch.as_tensor(q0[i:i+6],device=dev,dtype=torch.float32).unsqueeze(1)
                m=model.loc.binary_mask(q,v)
                # 原十四项基于解码原始概率平滑，缓存 Q 已乘有效视野，仅重建区域深度分数作核对。
                l,ng,_,_=spatial(q,f2,v)
                ans[tag+'14'].append(model.loc.score(model.loc.from_mask(m,gray,v)).flatten().cpu().numpy())
                ans[tag+'r'].append(predict(torch.cat((l,l-ng),1).cpu().numpy().astype('d'),model.heads['O']['ring']))
        o={k:np.concatenate(t).astype('d') for k,t in ans.items()}
        assert max(abs(o['a']-a))<1.e-4
        delta=max(abs(o['measuredr']-origr))
        assert delta<1e-4,delta
        check.append(float(delta))
        for name,f,r in [('pred',orig14,origr),('only14',o['manual14'],origr),('onlyregion',orig14,o['manualr']),('both',o['manual14'],o['manualr'])]:
            pr[s,name]=expit(a+.5*f+.5*r)
            if name=='pred':assert max(abs(pr[s,name]-z[s,'O_ring']))<1e-8
        for i,row in enumerate(obj):
            if valid[i]:detail.append(dict(seed=s,view=row['image_id'],zA=a[i],original14=orig14[i],original_r=origr[i],manual14=o['manual14'][i],manual_r=o['manualr'][i]))
        del model
    tab(post/'manual_regions_not_predictions.csv',detail)
    stats=[]
    for src in ['UCLM','OASBUD']:
        for g in ['all','low','mid','high']:
            m=valid&np.array([q['dataset']==src and (g=='all' or q['group']==g) for q in obj])
            y=np.array([int(q['label']) for q in obj])[m]
            cid=np.array([q['cluster'] for q in obj])[m]
            calc,*_=clusters(y,cid)
            base=[matrix(y,pr[s,'pred'][m]) for s in SEEDS]
            for method in ['pred','only14','onlyregion','both']:
                mat=[matrix(y,pr[s,method][m]) for s in SEEDS]
                ap=[average_precision_score(y,pr[s,method][m]) for s in SEEDS]
                v=np.array(mat)-np.array(base);avg=v.mean(0)
                row=dict(source=src,group=g,method=method,n=len(y),positive=int(y.sum()),AUROC=np.mean(mat),AP=np.mean(ap),delta=avg.mean(),**calc(avg),**{f'auc_{s}':mat[i].mean() for i,s in enumerate(SEEDS)},**{f'delta_{s}':v[i].mean() for i,s in enumerate(SEEDS)})
                stats.append(row)
                if g in ['low','all']:print(src,g,method,*[round(float(row[k]),4) for k in ['AUROC','AP','delta','lo','hi']],flush=True)
    tab(post/'manual_region_effect.csv',stats)
    save(post/'audit.json',dict(original=sha(D/'sealed.json'),code=sha(Path(__file__)),plan=sha(post/'plan.txt'),max_feature_error=check))
if __name__=='__main__':probe()
