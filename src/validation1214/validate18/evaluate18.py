"""只在三次推理封存后读取官方真值。每位患者一幅图。同一批患者同时对所有重复和方法重抽样。"""
from pathlib import Path
import sys,os
H=Path(__file__).parent.resolve()
B=Path(os.environ.get('ROOT17',H.parent/'17_冻结A3与Q的融合小试'))
sys.path.insert(0,str(B))
from paths16 import *
from metrics16 import binary_metrics,boot_weights,matrix,interval
from scipy.special import expit
I=H/'incoming';D=H/'frozen';E=H/'evaluation';E.mkdir(exist_ok=True)
K=['auroc','ap','sensitivity','specificity','f1','accuracy','balanced_accuracy','tp','fp','tn','fn']
names={'R':'原始 ResNet-18','A3':'原 A3','B4':'原 B4','O_inside':'B4 加病灶内部','O_globalref':'B4 加病灶与整图参照','O_ring':'B4 加病灶与邻域差','R_ring':'匹配 R 加病灶与邻域差','A3_ring':'匹配 A3 加病灶与邻域差'}
for j in ['R','A3']:
    for n,t in [('inside','病灶内部'),('globalref','病灶与整图参照')]:names[j+'_'+n]='匹配 '+j+' 加'+t
groups={'all':'全部','low':'最低占比','mid':'中占比','high':'较高占比'}
pairs=[('O_ring','B4'),('O_ring','R'),('O_ring','A3'),('O_ring','O_inside'),('O_ring','O_globalref'),('A3_ring','R_ring'),('O_ring','R_ring'),('A3','R'),('B4','A3'),('R_ring','R'),('A3_ring','A3'),('A3_ring','A3_globalref'),('R_ring','R_globalref')]
def locked():
    seal=js(D/'sealed.json'); assert sha(D/'lock.json')==seal['lock']
    for f,h in seal['hashes'].items():assert sha(D/f)==h
    info=js(D/'lock.json')
    assert sha(H/'protocol18.txt')==info['protocol'] and sha(H/'run18.py')==info['script']
    assert sha(I/'tcia.xlsx')==info['sheet'] and sha(I/'tcia.zip')==info['archive']
    assert sha(D/'inputs.csv')==info['manifest']
    data={r['image_id']:r for r in rows(I/'labels_offline.csv')}
    for r in js(D/'exclusions.json')['excluded']:
        if r['why']!='existing':assert data[r['why']]['label']==data[r['image_id']]['label']
    ids=np.array([r['image_id'] for r in rows(D/'inputs.csv')]);assert len(ids)==len(set(ids))==info['n']
    y=np.array([int(data[t]['label']) for t in ids]);occ=np.array([float(data[t]['occupancy']) for t in ids])
    st=np.array(['low','mid','high'])[np.searchsorted(info['cuts'],occ,side='left')]
    scores={};thr={}
    for s in SEEDS:
        raw=rows(D/f'pred_{s}.csv');assert [r['image_id'] for r in raw]==list(ids)
        thr[s]=info['models'][str(s)]['th']
        assert set(thr[s])==set(names)
        for t in names:scores[s,t]=np.array([float(r[t]) for r in raw])
        with np.load(D/f'raw_{s}.npz') as raw:
            for tag in ['A3','R','O']:
                base=raw['R' if tag=='R' else 'A3'].astype(float)+.5*raw[tag+'_14']
                for rule in ['inside','globalref','ring']:
                    test=expit(base+.5*raw[tag+'_r_'+rule])
                    assert np.max(abs(test-scores[s,tag+'_'+rule]))<1e-8
    return ids,y,st,occ,scores,thr
def main():
    ids,y,st,occ,scores,thr=locked()
    tab(E/'case_groups.csv',[dict(image=im,label=int(y[i]),occupancy=occ[i],group=st[i]) for i,im in enumerate(ids)])
    stats=[];P=[];rem=[];trans=[];mean=[]
    for group in groups:
        choose=(st==group) if group!='all' else np.ones(len(ids),bool)
        lab=y[choose];ii=ids[choose];ok=np.unique(lab).size==2
        if ok:a,b=boot_weights(lab,ii,reps=2000)
        matrices={};res={};pred={}
        for rule in ['val','fixed']:
            for t in names:
                for s in SEEDS:
                    p=scores[s,t][choose];th=thr[s][t] if rule=='val' else .5
                    met=binary_metrics(lab,p,th)
                    res[s,t]=met;pred[s,t]=p>=th
                    if ok:matrices[s,t]=matrix(lab,p)
                    stats.append(dict(group=group,method=t,name=names[t],seed=s,rule=rule,**met))
                mean.append(dict(group=group,method=t,name=names[t],rule=rule,n=len(lab),positives=int(lab.sum()),
                     **{m:float(np.mean([res[s,t][m] for s in SEEDS])) if all(res[s,t][m] is not None for s in SEEDS) else None for m in K}))
            for j,u in pairs:
                mats=[]
                for s in SEEDS:
                    got=pred[s,j];was=pred[s,u];pos=lab.astype(bool)
                    trans.append(dict(group=group,method=j,reference=u,rule=rule,seed=s,
                                 new_tp=int((got&~was&pos).sum()),lost_tp=int((~got&was&pos).sum()),
                                 new_fp=int((got&~was&~pos).sum()),removed_fp=int((~got&was&~pos).sum())))
                    if rule!='val' or not ok:continue
                    dd=matrices[s,j]-matrices[s,u];mats.append(dd)
                    delta={m:float(res[s,j][m]-res[s,u][m]) for m in K}
                    assert abs(dd.mean()-delta['auroc'])<1.e-10
                    lo,hi=interval(a,b,dd)
                    P.append(dict(group=group,method=j,reference=u,seed=str(s),**delta,lo95=lo,hi95=hi))
                if rule!='val' or not ok:continue
                # 每次抽样先在同一患者样本上求三次 AUROC 差的平均，不把三份预测记录当作三倍病例。
                dd=np.mean(mats,axis=0);lo,hi=interval(a,b,dd)
                av={m:float(np.mean([res[s,j][m]-res[s,u][m] for s in SEEDS])) for m in K}
                P.append(dict(group=group,method=j,reference=u,seed='mean',**av,lo95=lo,hi95=hi))
                if group=='low' and lab.sum()>1:
                    for case in ii[lab==1]:
                        row=dict(method=j,reference=u,excluded=case)
                        for s,m in zip([*SEEDS,'mean'],[*mats,dd]):row['diff_'+str(s)]=m[ii[lab==1]!=case].mean()
                        rem.append(row)
    for name,obj in [('metrics',stats),('means',mean),('paired',P),('remove_one',rem),('switches',trans)]:
        if obj:tab(E/(name+'.csv'),obj)
    tab(E/'01_三次平均指标.csv',[dict(组别=groups[x['group']],模型=x['name'],例数=x['n'],恶性=x['positives'],
        AUROC=x['auroc'],AP=x['ap'],敏感度=x['sensitivity'],特异度=x['specificity'],F1=x['f1'],平均漏检=x['fn'],平均误报=x['fp']) for x in mean if x['rule']=='val'])
    print('N',len(ids),'cases, metrics',len(stats),'pairs',len(P),'transitions',len(trans))
    for group in groups:
        for x in mean:
            if x['rule']=='val' and x['group']==group and x['method'] in ['R','B4','O_ring','A3_ring','R_ring','O_globalref','O_inside','A3']:
                print(group,x['method'],*(round(x[k],4) for k in K[:5]))
if __name__=='__main__':main()
