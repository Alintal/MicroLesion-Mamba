"""冻结 A3、原定位器、十四项评分。训练和重放新融合模块，不打开真实掩膜。
三个配置参数决定每幅图的融合强度。比较固定系数、可学习常数和逐图门的贡献。
"""
from paths16 import *
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from utils.metrics import aggregate_patients,select_youden_threshold
def inputs(s,k):
    # 只允许读取已验证的预测/特征，不把分层用的任何真值掩膜引入模型。
    p=CACHE/f'{s}_{k}.npz';p2=PREV/'features'/p.name
    for f in [p,p2]:assert sha(f)==js(f.with_suffix('.json'))['sha256']
    with old(s,k) as f,np.load(p,allow_pickle=False) as g,np.load(p2,allow_pickle=False) as x:
        d={t:f[t].astype('d') for t in ['za','zr','zl','R2D','A32O']}
        for key in ['images','pid','y']:d[key]=f[key]
        assert list(f['images'])==list(g['images'])==list(x['images'])==[r['image_id'] for r in ref(k)]
        assert list(f['y'])==[int(r['label']) for r in ref(k)]
        if k!='external':assert list(f['pid'])==[r['patient_id'] for r in ref(k)]
        # 预测面积使用有效视野分母，集中度衡量高概率响应在全部预测质量中的占比。
        d['q']=np.stack([np.log(g['area'].astype('d').clip(1e-10)),g['concentration'].astype('d')],axis=1)
        for tag,lesion in [('pre',x['X2O'].astype('d')),('post',d['A32O'])]:
            d[tag]=np.c_[lesion,lesion-g[tag+'S'].astype('d')]
        assert all(np.isfinite(d[v]).all() for v in ['q','za','zr','zl','pre','post','R2D'])
        return d
def scaling(x,w):
    scale=StandardScaler().fit(x,sample_weight=w)
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist())
def norm(x,h):return (x-np.array(h['mean']))/np.array(h['scale'])
def fit_read(x,y,w,s):
    # 与前一轮冻结区域探针相同的正则强度，患者的所有图像合计权重为 1。
    h=scaling(x,w)
    clf=LogisticRegression(C=.3,solver='lbfgs',max_iter=2000,tol=1.e-7,random_state=s)
    clf.fit(norm(x,h),y,sample_weight=w)
    assert clf.n_iter_[0]<2000
    return dict(h,coef=clf.coef_[0].tolist(),bias=float(clf.intercept_[0]))
def predict(x,h):return norm(x,h)@np.array(h['coef'])+h['bias']
def fold_ids(d,s):
    # 每个患者只能进入一个折；折外只针对新增区域评分，原 A3 和第四章仍为全训练集原模型。
    ids,inv=np.unique(d['pid'],return_inverse=True)
    label=[]
    for person in ids:
        y=np.unique(d['y'][d['pid']==person]);assert len(y)==1;label.append(y[0])
    assert len(ids)==744
    fi=np.full(len(ids),-1)
    for i,(_,hold) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=s).split(ids,label)):
        fi[hold]=i
    assert min(fi)==0
    return fi[inv]
def door(x,obj):
    z=norm(x,obj)
    v=np.c_[np.ones(len(z)),z] if len(obj['theta'])==3 else np.ones((len(z),1))
    return expit(v@obj['theta'])
def fit_gate(d,r,w,constant=False,mix=False):
    # 直接优化融合后的良恶性交叉熵，以折外区域分数 r 避免用新头训练集拟合值决定其可靠性。
    # 残差式 z=B4+g*r，凸组合式 z=B4+g*(r-za)。两种方式都完整保留原 0.5*zl。
    scale=scaling(d['q'],w)
    u=norm(d['q'],scale)
    a=np.ones((len(r),1)) if constant else np.c_[np.ones(len(u)),u]
    base=d['za']+.5*d['zl']; delta=r-d['za'] if mix else r
    def objective(t):
        gate=expit(a@t);z=base+gate*delta
        loss=w@(np.logaddexp(0.,z)-d['y']*z)+.5*(t@t)
        grad=a.T@(w*(expit(z)-d['y'])*delta*gate*(1-gate))+t
        return float(loss),grad
    res=minimize(objective,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':500,'gtol':1e-9,'ftol':1e-14})
    assert np.linalg.norm(res.jac)<1e-4,res
    return dict(scale,theta=res.x.tolist(),gradient=float(np.linalg.norm(res.jac)),objective=float(res.fun))
def predict_all(d,h):
    r={j:predict(d[j],obj) for j,obj in h['read'].items()}
    g={j:door(d['q'],obj) for j,obj in h['gate'].items()}
    a=d['za'];z=d['zl'];b=a+.5*z
    # 不将独立 ResNet-18 的特征或分数接到本方法。R 两项只用于对照。
    models={'R':d['zr'],'R_roi':r['R2D'],'R_plus':d['zr']+.5*r['R2D'],
            'A3':a,'B4':b,'A3_roi':a+.5*r['A32O'],'B4_roi':b+.5*r['A32O'],
            'Ring_half':b+.5*r['post'],'Ring_constant':b+g['constant']*r['post'],
            'F':b+g['post']*r['post'],'F_no14':a+g['post']*r['post'],
            'F_pre':b+g['pre']*r['pre'],'F_mix':b+g['mix']*(r['post']-a)}
    detail={'g':g['post'],'g_pre':g['pre'],'g_mix':g['mix'],'z14':z,'r':r['post'],'area_pred':np.exp(d['q'][:,0]),'concentration':d['q'][:,1]}
    assert np.allclose(models['F']-models['F_no14'],.5*z,atol=1e-10)
    return models,detail
def threshold(d,z):
    return float(select_youden_threshold(aggregate_patients([dict(patient_id=j,label=int(y),probability=float(p))
                          for j,y,p in zip(d['pid'],d['y'],expit(z))])))
def train(s):
    d=inputs(s,'train');v=inputs(s,'val')
    assert set(d['pid']).isdisjoint(v['pid'])
    count=Counter(d['pid']);w=np.array([1/count[p] for p in d['pid']]);assert abs(w.sum()-744)<1e-6
    f=fold_ids(d,s);oof={};head={};cv={}
    for key in ['post','pre','A32O','R2D']:
        x=d[key];head[key]=fit_read(x,d['y'],w,s)
        if key in ['pre','post']:
            r=np.full(len(f),np.nan);cv[key]=[]
            for i in range(5):
                keep=f!=i
                h=fit_read(x[keep],d['y'][keep],w[keep],s)
                cv[key].append(h)
                r[~keep]=predict(x[~keep],h)
            assert np.isfinite(r).all()
            oof[key]=r
    gates={tag:fit_gate(d,oof[tag],w) for tag in ['pre','post']}
    gates['constant']=fit_gate(d,oof['post'],w,constant=True)
    gates['mix']=fit_gate(d,oof['post'],w,mix=True)
    package=dict(read=head,gate=gates,seed=s,protocol_hash=sha(HERE/'protocol.txt'),script_hash=sha(Path(__file__)))
    pred,_=predict_all(v,package)
    package['threshold']={j:threshold(v,z) for j,z in pred.items()}
    dst=OUT/str(s)
    save(dst/'lock.json',package);save(dst/'cv.json',cv)
    tab(dst/'train_oof.csv',[dict(image=q,patient=p,fold=int(f[i]),y=int(d['y'][i]),r_post=oof['post'][i],r_pre=oof['pre'][i]) for i,(q,p) in enumerate(zip(d['images'],d['pid']))])
    print('Locked',s,sha(dst/'lock.json'),gates['post']['theta'],time.ctime())
if __name__=='__main__':
    for s in SEEDS:train(s)
