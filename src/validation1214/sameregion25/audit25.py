"""按归档逐图分数重算三种对照，并复核来自不同程序的输入与权重。"""
from paired25 import *
from scipy.special import logit
from sklearn.metrics import confusion_matrix
F14=Path(os.environ.get('FORMAL14',ROOT25.parent/'2254_正式补充实验最终汇总'))
X=ROOT25/'gate_check';J=ROOT25/'gate_replay'
def main():
    # 两套主干权重和对应身份对齐，原论文的 A3 与全图共享组参数量逐次相同。
    logs=js(X/'audit.json')
    for p,h in logs['source'].items():assert sha(F14/p)==h
    a={(r['source'],r['scope'],int(r['seed']),r['model'],r['local']):r for r in rows(X/'metrics.csv')}
    b={(r['source'],r['scope'],int(r['seed']),r['intervention'],r['mode']):r for r in rows(J/'metrics.csv')}
    counts=[0,0];check=0
    def verify(t,p,y):
        assert abs(roc_auc_score(y,p)-float(t['auroc']))<1e-9
        assert abs(average_precision_score(y,p)-float(t['ap']))<1e-9
        conf=confusion_matrix(y,p>=float(t['threshold']),labels=[0,1]).ravel()
        assert list(conf)==[int(t[i]) for i in ['tn','fp','fn','tp']]
    for s in SEEDS:
        meta={bb:js(F14/f'studies/main24/{bb}_{s}/COMPLETE.json') for bb in ['R','A3','Gshare']}
        assert meta['A3']['params']==meta['Gshare']['params']
        for bb in ['R','A3']:
            assert meta[bb]['best']==sha(origin(s,bb))
            check+=1
        for k in SITES:
            ids,cid,y,g,src=cohorts(k)
            with np.load(E/f'{s}_{k}_scores.npz') as pp,np.load(J/f'{s}_{k}.npz') as replay:
                assert np.array_equal(ids,replay['ids'])
                assert np.array_equal(replay['gated_full'],replay['gated_hold'])
                if k in ['test','external']:
                    with np.load(X/f'{k}_{s}.npz') as fixed:
                        assert np.array_equal(fixed['ids'],ids)
                        d=pack(s,k)
                        # 用已封存的十四项和局部深度头重算，验证取样项确实共用。
                        for n,t in [('R','R'),('O','Post')]:
                            comp=.5*(d[n+'_z14'].astype('d')+logit(pp[f'{n}.2.{t}.ring']))
                            assert np.max(abs(fixed['local_'+n]-comp))<1e-9
                        z={i:fixed[i] for i in fixed.files if i.startswith(('z_','local_'))}
                for c in set(src):
                    for scope,lab,cl,sel in masks(c,y,cid,g,src):
                        if k in ['test','external']:
                            for bb in ['R','A3','C1','Gshare','A0','A2']:
                                for q in ['none','R','O']:
                                    t=a[c,scope,s,bb,q];v=sel(expit(z['z_'+bb]+z['local_'+q]))
                                    verify(t,v,lab);counts[0]+=1
                        for bb in ['shared','gated']:
                            for mode in ['global','hold','full']:
                                verify(b[c,scope,s,bb,mode],sel(replay[bb+'_'+mode]),lab)
                                counts[1]+=1
    assert counts==[486,378]
    obj=dict(weights_verified=check,independent_audits=counts,primary=js(E/'verification.json'),source=sha(Path(__file__)))
    save(ROOT25/'audit25.json',obj)
    print('PASS',obj)
if __name__=='__main__':main()
