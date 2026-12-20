"""对原始表、原始掩膜、分层、独立概率重算和混淆计数做第二次核验。"""
from evaluate18 import *
import zipfile,io
from PIL import Image
from scipy.stats import rankdata
def verify():
    ids,y,st,occ,p,th=locked();K0=js(D/'lock.json')
    # 直接从原始打包文件复核掩膜非零像素与尺寸。RGBA 以灰度通道计算，不把 alpha 当作前景。
    meta={r['image_id']:r for r in rows(I/'labels_offline.csv')}
    with zipfile.ZipFile(I/'tcia.zip') as z:
        lookup={Path(j).name:j for j in z.namelist()}
        for i,k in enumerate(ids):
            r=meta[k]
            image=Image.open(io.BytesIO(z.read(lookup[k])))
            mask=Image.open(io.BytesIO(z.read(lookup[r['mask_id']])))
            assert image.size==mask.size
            vals=np.array(mask.convert('RGB'))
            assert np.all(vals[:,:,0]==vals[:,:,1]) and np.all(vals[:,:,1]==vals[:,:,2])
            assert abs(float((vals[:,:,0]!=0).mean())-occ[i])<1e-12
    cnt=0
    for v in rows(E/'metrics.csv'):
        s=int(v['seed']);j=v['method'];group=v['group']
        m=(st==group) if group!='all' else np.ones(len(y),bool)
        a=y[m];b=p[s,j][m]
        n=a.sum();k=len(a)-n
        auc=(rankdata(b)[a==1].sum()-n*(n+1)*.5)/(n*k)
        ii=np.argsort(-b);end=np.r_[np.flatnonzero(np.diff(b[ii])!=0),len(b)-1]
        hits=np.cumsum(a[ii])[end];ap=(np.diff(np.r_[0,hits])*(hits/(end+1))).sum()/n
        assert abs(auc-float(v['auroc']))<1e-10 and abs(ap-float(v['ap']))<1e-10
        cut=th[s][j] if v['rule']=='val' else .5
        assert cut==float(v['threshold'])
        tn,fp,fn,tp=np.bincount(a*2+(b>=cut).astype(int),minlength=4)
        assert [int(v[j]) for j in ['tp','fn','fp','tn']]==[tp,fn,fp,tn]
        for j,u in [('sensitivity',tp/n),('specificity',tn/k),('f1',2*tp/(2*tp+fn+fp))]:
            assert abs(float(v[j])-u)<1.e-10
        cnt+=1
    # 使用锁定文件内的原始参数，逐项重建区域分数和最终概率，绕开原融合函数。
    errors=[]
    for s in SEEDS:
        with np.load(D/f'raw_{s}.npz') as raw:
            for tag in ['A3','R','O']:
                h=B/'results'/str(s)/tag/'reference.json'
                assert sha(h)==K0['models'][str(s)]['heads'][tag]
                hd=js(h)['read']
                l=raw[tag+'_L'].astype(float);g=raw[tag+'_G'].astype(float);v=raw[tag+'_S'].astype(float)
                for name,x in [('inside',l),('ring',np.c_[l,l-v]),('globalref',np.c_[l,l-g])]:
                    head=hd[name]
                    score=((x-head['mean'])/head['scale']*head['coef']).sum(1)+head['bias']
                    z=raw['R' if tag=='R' else 'A3'].astype(float)+.5*raw[tag+'_14']+.5*score
                    err=max(abs(p[s,tag+'_'+name]-1./(1.+np.exp(-z))))
                    assert err<1e-10
                    errors.append(err)
    print('PASS',cnt,'sets, largest absolute probability error',max(errors),'n',len(ids))
    save(E/'verification.json',dict(n=len(ids),metrics=cnt,max_abs_error=max(errors),result='PASS'))
if __name__=='__main__':verify()
