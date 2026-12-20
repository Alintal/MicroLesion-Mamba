"""以原始文件、掩膜和锁定的头参数独立核对新队列。"""
from evaluate24 import *
import zipfile,io,hashlib
from scipy.io import loadmat
from PIL import Image
from scipy.stats import rankdata
def check():
    records,z,th=locked()
    # 核对原图标签和面积，人工信息只检查分组。
    with zipfile.ZipFile(H/'source/uclm.zip') as g:
        fn,=[p for p in g.namelist() if p.endswith('/INFO.csv')];rt=fn[:-8]
        truth={i['Image']:i for i in csv.DictReader(io.StringIO(g.read(fn).decode('utf-8-sig')),delimiter=';')}
        for r in records:
            if r['dataset']!='UCLM': continue
            n=r['image_id'][2:];raw=g.read(rt+'images/'+n)
            assert hashlib.sha256(raw).hexdigest()==sha(I/'images'/r['image_id'])
            a=Image.open(io.BytesIO(raw));b=Image.open(io.BytesIO(g.read(rt+'masks/'+n))).convert('RGB')
            assert truth[n]['Label']==('Malignant' if int(r['label']) else 'Benign')
            px=sum(k for k,c in b.getcolors() if c!=(0,0,0))
            if a.size==b.size:assert px/b.height/b.width==float(r['occupancy']) or abs(float(r['occupancy'])-px/b.height/b.width)<1e-12
            else:assert r['group']=='missing'
            assert r['cluster']==n[:4]
    q=loadmat(str(H/'source/OASBUD.mat'),struct_as_record=True)['data'][0]
    assert sum(int(row['class'].item()) for row in q)==52
    assert np.array_equal(q[24]['rf2'],q[25]['rf1'])
    for r in records:
        if r['dataset']!='OASBUD':continue
        idx=int(r['image_id'][2:5]);assert idx not in (25,26)
        v=q[idx-1];assert int(v['class'].item())==int(r['label'])
        assert r['cluster']==f'lesion{idx:03d}'
        p=v['roi'+r['view']];assert abs(float(r['occupancy'])-np.count_nonzero(p)/p.size)<1e-11
    del q
    # 不调用原融合模块，直接用已保存的原始特征、截距与线性权重重新构建概率。
    err=[]
    for s in SEEDS:
        with np.load(D/f'raw_{s}.npz') as dat:
            for tag in ['O','A3','R']:
                feat=[dat[tag+'_'+a].astype(float) for a in ['L','G','S']]
                l,g,ng=feat
                read=js(HERE/'results'/str(s)/tag/'reference.json')['read']
                for rule,x in [('inside',l),('globalref',np.c_[l,l-g]),('ring',np.c_[l,l-ng])]:
                    m=read[rule];r=(((x-m['mean'])/m['scale'])*m['coef']).sum(1)+m['bias']
                    score=dat['R' if tag=='R' else 'A3'].astype(float)+.5*(dat[tag+'_14'].astype(float)+r)
                    err.append(float(abs(expit(score)-z[s,tag+'_'+rule]).max()))
    assert max(err)<1.e-8
    total=0
    data={(i['source'],i['group'],i['method'],int(i['seed']),i['rule']):i for i in rows(E/'metrics.csv')}
    for src,mode,cl,y,p in blocks(records,z):
        if not len(y):continue
        for (s,n),v in p.items():
            for rule,threshold in [('val',th[s][n]),('fixed',.5)]:
                r=data[src,mode,n,s,rule]
                a,b=int(y.sum()),int((1-y).sum())
                if a*b:
                    rank=(rankdata(v)[y==1].sum()-a*(a+1)/2)/(a*b)
                    order=np.argsort(-v);last=np.r_[np.where(np.diff(v[order])!=0)[0],len(v)-1];tp=np.cumsum(y[order])[last]
                    ap=(np.diff(np.r_[0,tp])*tp/(last+1)).sum()/a
                    assert abs(float(r['auroc'])-rank)<1.e-10 and abs(float(r['ap'])-ap)<1.e-10
                pred=(v>=threshold).astype(int)
                tn,fp,fn,tp=np.bincount(y*2+pred,minlength=4)
                assert [int(r[q]) for q in ['tn','fp','fn','tp']]==[tn,fp,fn,tp]
                for m,top,bot in [('sensitivity',tp,tp+fn),('specificity',tn,tn+fp),('f1',2*tp,2*tp+fp+fn)]:
                    if bot:assert abs(float(r[m])-top/bot)<1.e-10
                total+=1
    assert total==len(data)
    print('PASS',len(records),'image checks',total,'metric sets','max abs reconstruction error',max(err))
    save(E/'verification.json',dict(n=len(records),metrics=total,reconstruction_max=max(err),code=sha(Path(__file__)),checksums={f.name:sha(f) for f in E.glob('*.csv')}))
if __name__=='__main__':check()
