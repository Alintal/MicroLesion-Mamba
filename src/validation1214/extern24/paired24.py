"""按同一来源内的患者、病灶或图像成组重抽。汇总跨队列，不把各来源混成一组。"""
from five24 import *
def main():
    avg=rows(T/'diff.csv')
    verify=rows(E/'paired.csv')
    data=[];checks=[]
    for src,cluster,labels,grp,scores,thr in datasets():
        for g in ['all','low','mid','high']:
            sel=(grp==g) if g!='all' else np.ones(len(grp),bool)
            y=labels[sel];cid=cluster[sel]
            if len(set(y))<2:continue
            calc,wt,different,ids=clusters(y,cid)
            mats={k:np.mean([matrix(y,scores[s,k][sel]) for s in SEEDS],0) for k in names}
            for key,baseline in pairs:
                delta=mats[key]-mats[baseline]
                entry=next(r for r in avg if (r['source'],r['group'],r['method'],r['ref'])==(src,g,key,baseline))
                assert abs(delta.mean()-float(entry['auroc']))<1e-10
                # 已保存的预测不变。对同一批重抽对象做三次训练差值的均值。
                ci=calc(delta)
                if src in ['UCLM','OASBUD']:
                    old=next((r for r in verify if (r['source'],r['group'],r['method'],r['ref'],r['seed'])==(src,g,key,baseline,'mean')),None)
                    if old:
                        assert abs(float(old['lo'])-ci['lo'])<1.e-10 and abs(float(old['hi'])-ci['hi'])<1.e-10
                        checks.append(True)
                data.append(dict(source=src,group=g,method=key,ref=baseline,unit=dict(BRA='患者',OASBUD='病灶',UCLM='患者',BUSI='图像',Br='图像')[src],n=len(y),positive=int(y.sum()),groups=len(ids),groups_pos=len(set(cid[y==1])),groups_neg=len(set(cid[y==0])),delta=delta.mean(),**ci,cluster_equal=np.average(delta,weights=wt),exclude_same_cluster=delta[different].mean()))
                if g=='low' and key=='O_ring' and baseline in ['R','B4']:print(src,baseline,len(set(cid[y==1])),*(round(v,4) for v in [delta.mean(),ci['lo'],ci['hi']]))
    tab(T/'paired_ci.csv',data)
    print('Verified',len(checks),'new cohort CI. Comparison total',len(data))
if __name__=='__main__':main()
