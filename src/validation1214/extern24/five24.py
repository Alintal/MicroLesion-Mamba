"""把旧三队列和两个新来源按一致的图像级口径列出。各队列独立统计，不把患者和图像平均。"""
from evaluate24 import *
R18=Path(os.environ.get('STUDY18',H.parent/'18_冻结融合外部独立复核'))
T=H/'comparison';T.mkdir(exist_ok=True)
titles={'BRA':'BUS-BRA','BUSI':'BUSI','Br':'BrEaST','UCLM':'BUS-UCLM','OASBUD':'OASBUD'}
order=list(titles)
groups={'all':'全部图像','low':'最低占比','mid':'中占比','high':'较高占比'}
def datasets():
    obj,z,thr=locked()
    assert js(R18/'frozen/lock.json')['models']==js(D/'lock.json')['models']
    for k,src in [('test','BRA'),('external','BUSI')]:
        data={}
        for s in SEEDS:
            root=HERE/'results'/str(s)
            old=rows(root/f'{k}_predictions.csv')
            refs=rows(root/f'{k}_reference.csv')
            assert [r['image'] for r in old]==[r['image'] for r in refs]==[r['image_id'] for r in ref(k)]
            for j in names:
                rr=old if j in ['R','A3','B4'] else refs
                data[s,j]=np.array([float(r['p_'+j]) for r in rr])
            assert np.allclose([float(r['p_Ring_half']) for r in old],data[s,'O_ring'],rtol=0,atol=1.e-10)
        yield src,np.array([r['patient'] if k=='test' else r['image'] for r in old]),np.array([int(r['label']) for r in old]),np.array([r['group'] for r in old]),data,thr
    b=rows(R18/'evaluation/case_groups.csv');data={}
    for s in SEEDS:
        rr=rows(R18/f'frozen/pred_{s}.csv')
        assert [r['image'] for r in b]==[r['image_id'] for r in rr]
        for j in names:data[s,j]=np.array([float(r[j]) for r in rr])
    yield 'Br',np.array([r['image'] for r in b]),np.array([int(r['label']) for r in b]),np.array([r['group'] for r in b]),data,thr
    for src in ['UCLM','OASBUD']:
        subset=np.array([r['dataset']==src for r in obj])
        yield src,np.array([r['cluster'] for r in obj])[subset],np.array([int(r['label']) for r in obj])[subset],np.array([r['group'] for r in obj])[subset],{k:v[subset] for k,v in z.items()},thr
def main():
    m=[];a=[];d=[];nt=[];old=rows(E/'metrics.csv')
    for src,cl,y,st,data,thr in datasets():
        assert len(cl)==len(y) and set(st)<=set(groups)|{'missing'}
        print(src,len(y),set(st))
        for g in groups:
            mask=st==g if g!='all' else np.ones(len(y),dtype=bool)
            lab=y[mask]
            common=dict(source=src,group=g,n=len(lab),pos=int(lab.sum()))
            sets={}
            for j in names:
                for s in SEEDS:
                    x=binary_metrics(lab,data[s,j][mask],thr[s][j]);sets[s,j]=x
                    if src in ['UCLM','OASBUD']:
                        rr,=[r for r in old if r['source']==src and r['group']==g and r['rule']=='val' and r['seed']==str(s) and r['method']==j]
                        for k in keys[:5]:assert abs(float(rr[k])-x[k])<1.e-10
                    a.append(dict(common,method=j,seed=s,**{k:x[k] for k in keys+['threshold']}))
                m.append(dict(common,method=j,**{k:average([sets[s,j][k] for s in SEEDS]) for k in keys}))
            for j,r in pairs:
                v={k:[sets[s,j][k]-sets[s,r][k] for s in SEEDS] for k in keys[:5]}
                d.append(dict(common,method=j,ref=r,**{k:np.mean(vals) for k,vals in v.items()},**{k+'_wins':int(sum(q>1.e-12 for q in vals)) for k,vals in v.items()},**{'auroc_'+str(s):v['auroc'][i] for i,s in enumerate(SEEDS)}))
    for name,dd in [('means',m),('seeds',a),('diff',d)]:tab(T/(name+'.csv'),dd)
    for g in ('all','low'):
        for j in order:
            rec=[q for q in m if q['group']==g and q['source']==j]
            print(g,j,*[str(k)+' '+format(next(x['auroc'] for x in rec if x['method']==k),'.4f') for k in ['R','A3','B4','O_ring','R_ring','A3_ring']])
        for i,r in [('O_ring','B4'),('O_ring','R'),('O_ring','R_ring'),('A3_ring','R_ring'),('O_ring','O_inside')]:
            rec=[q for q in d if q['group']==g and q['method']==i and q['ref']==r]
            print(g,i,r,[(q['auroc_wins'],q['ap_wins']) for q in rec])
    def basic(row):
        return dict(队列=titles[row['source']],范围=groups[row['group']],图像数=row['n'],恶性数=row['pos'],模型=names[row['method']])
    for file,dd in [('01_五队列均值.csv',m),('02_五队列逐次指标.csv',a)]:
        tab(T/file,[dict(basic(q),重复编号=q.get('seed','三次均值'),AUROC=round(q['auroc'],6),AP=round(q['ap'],6),敏感度百分比=round(100*q['sensitivity'],3),特异度百分比=round(100*q['specificity'],3),F1百分比=round(100*q['f1'],3),检出=round(q['tp'],2),漏判=round(q['fn'],2),误报=round(q['fp'],2),正确阴性=round(q['tn'],2)) for q in dd])
    tab(T/'03_五队列配对方向.csv',[dict(basic(q),参照=names[q['ref']],AUROC差=round(q['auroc'],6),AP差=round(q['ap'],6),AUROC上升次数=q['auroc_wins'],AP上升次数=q['ap_wins'],**{'AUROC差_重复'+str(i+1):round(q['auroc_'+str(s)],6) for i,s in enumerate(SEEDS)}) for q in d])
if __name__=='__main__':main()
