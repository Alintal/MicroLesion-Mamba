"""只重放原模型。在一幅图、同一个 Q 下，三种特征使用同一组取样权重。"""
import sys,os,time,hashlib
from pathlib import Path
HOME25=Path(__file__).resolve().parent
ARCH24=Path(os.environ.get('DATA24',HOME25.parent/'24_冻结方案跨数据集验证'))
sys.path.insert(0,str(ARCH24))
from run24 import Freeze,ImagePreprocessor,PreprocessConfig,torch,scan16,image_fields,F,decoded_hash
from paths16 import *
from fusion17 import predict,expit
BR=Path(os.environ.get('STUDY18',HOME25.parent/'18_冻结融合外部独立复核'))
IMG=Path(os.environ.get('F17IMAGES',HOME25.parent/'aux16/cache'))
Z=HOME25/'frozen';Z.mkdir(exist_ok=True)
PROTOCOL='976f707c83306d88496d24a5a231a710c47e3b08acfff0218f3af8de0cfeb193'
def inputs25(k):
    # 外部清单不含分组及诊断。内部图像缓存带有前次校验值。
    if k in SPLITS:
        p=IMG/(k+'_image.npy');status=js(p.with_suffix('.json'))
        assert sha(p)==status['digest'] and status['prep']==js(ARC/'features/weight_17.json')['prep']
        ids=[r['image_id'] for r in ref(k)]
        return ids,np.load(p,mmap_mode='r'),sha(p)
    p=BR if k=='Br' else ARCH24
    records=rows(p/'frozen/inputs.csv');ids=[];a=[]
    prep=ImagePreprocessor(PreprocessConfig(**js(ARC/'features/weight_17.json')['prep']))
    for r in records:
        f=p/'incoming/images'/r['image_id']
        assert sha(f)==r['file_sha256'] and decoded_hash(f)==r['pixel_sha256']
        ids.append(r['image_id']);a.append(prep(f)[0].numpy())
    return ids,np.stack(a),sha(p/'frozen/inputs.csv')
def weigh(t):
    return t/t.sum((2,3),keepdim=True).clamp_min(1.e-12)
@torch.no_grad()
def extract(model,seed,k,ids,arr,dev):
    assert len(arr)==len(ids)==len(set(ids))
    out=defaultdict(list); hsh={q:hashlib.sha256() for q in ('O','R','A3')}
    for start in range(0,len(ids),6):
        x=torch.from_numpy(arr[start:start+6].copy()).unsqueeze(1).expand(-1,3,-1,-1).contiguous().to(dev)
        v=model.memo;v.clear()
        ans={t:net(x).flatten() for t,net in model.nets.items()}
        gray,valid=image_fields(x)
        features={i:{'R':v['R'+str(i)],'Pre':v['Pre'+str(i)],'Post':v['A3'+str(i)]} for i in [2,3]}
        for stage,block in features.items():
            for tag,f in block.items():
                d=128 if stage==2 else 256;side=32 if stage==2 else 16
                assert f.shape==(len(x),d,side,side)
                ans[f'G{stage}_{tag}']=f.mean((2,3))
        # O 用原 B4 中间层定位器；R、A3 采用各自独立拟合的同接口定位器。
        for source in ['O','R','A3']:
            if source=='O':
                loc=model.loc;q=loc.locate(v['u2'],v['u3'],v['g3'],gray).sigmoid()
            else:
                dec=model.matched[source];loc=dec.local
                fine,coarse=[v[source+str(i)].flatten(2).transpose(1,2) for i in [2,3]]
                q=dec(fine,coarse,gray).sigmoid()
            m=loc.binary_mask(q,valid);ans[source+'_z14']=loc.score(loc.from_mask(m,gray,valid)).flatten()
            q=q*valid
            a=F.avg_pool2d(q,2);vv=F.avg_pool2d(valid.float(),2)
            # 每个来源每幅图只算一次病灶图和外环，不在特征来源之间重算。
            b=(F.max_pool2d(a,7,1,3)-F.max_pool2d(a,3,1,1)).clamp_min(0)*vv
            miss=b.sum((2,3),keepdim=True)<1.e-10;b=torch.where(miss,vv,b)
            ans[source+'_empty']=miss.flatten()
            hsh[source].update(q.contiguous().cpu().numpy().tobytes())
            for stage,block in features.items():
                # 在32网格定义外环；到16网格时按比例汇总，保持同一实际空间范围。
                L,S=(weigh(t if stage==2 else F.avg_pool2d(t,2)) for t in (a,b))
                assert all(torch.max(abs(t.sum((2,3))-1))<1e-5 for t in (L,S))
                for tag,f in block.items():
                    ans[f'{source}{stage}_{tag}L']=(L*f).sum((2,3))
                    ans[f'{source}{stage}_{tag}S']=(S*f).sum((2,3))
        for name,val in ans.items():out[name].append(val.cpu().numpy())
    data={name:np.concatenate(val) for name,val in out.items()}
    assert all(np.isfinite(v).all() for v in data.values())
    return data,{n:obj.hexdigest() for n,obj in hsh.items()}
def validate(d,s,k,ids):
    errs={}
    def check(key,x,y):
        assert x.shape==y.shape,(key,x.shape,y.shape)
        e=float(abs(x-y).max());errs[key]=e
        assert e<.001,(k,s,key,e)
    if k in SPLITS:
        with old(s,k) as f, np.load(CACHE/f'{s}_{k}.npz') as g,np.load(PREV/'features'/f'{s}_{k}.npz') as a:
            assert list(f['images'])==list(g['images'])==list(a['images'])==ids
            for n,key in [('A3','za'),('R','zr'),('O_z14','zl'),('O2_PostL','A32O'),('R2_RL','R2D')]:
                check(n,d[n],f[key])
            check('pre',d['O2_PreL'],a['X2O'])
            for t in ['pre','post']:check(t+'S',d['O2_'+t.capitalize()+'S'],g[t+'S'])
    if k!='train' and k!='val':
        if k in SPLITS:
            tt=rows(OUT/str(s)/f'{k}_reference.csv');assert ids==[x['image'] for x in tt];pref='p_'
        else:
            tt=rows((BR if k=='Br' else ARCH24)/'frozen'/f'pred_{s}.csv')
            assert ids==[x['image_id'] for x in tt];pref=''
        for q,t in [('O','Post'),('A3','Post'),('R','R')]:
            h=js(OUT/str(s)/q/'reference.json')['read']['ring']
            a,b=[d[q+'2_'+t+c].astype('d') for c in ('L','S')]
            f=d['R' if q=='R' else 'A3'].astype('d')+.5*d[q+'_z14'].astype('d')+.5*predict(np.c_[a,a-b],h)
            check('parity_'+q,expit(f),np.array([float(row[pref+q+'_ring']) for row in tt]))
    return errs
if __name__=='__main__':
    assert sha(HOME25/'protocol25.txt')==PROTOCOL
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':save(Z/'kernel.json',scan16.validate());scan16.activate(True)
    print('inference',dev,torch.__version__,time.ctime())
    packs={k:inputs25(k) for k in SPLITS+['Br','new']}
    print('inputs',[(k,len(ids)) for k,(ids,_,_) in packs.items()],time.ctime())
    for s in SEEDS:
        model=Freeze(s,dev)
        for i in [2,3]:
            # 在 A3 进入整块双分支之前采集，明确不同于内部归一化和单独门控系数。
            def hook(module,inp,out,i=i):model.memo['Pre'+str(i)]=out.clone()
            getattr(model.nets['A3'].backbone,'layer'+str(i)).register_forward_hook(hook)
        for k,(ids,arr,digest) in packs.items():
            path=Z/f'{s}_{k}.npz';jfile=path.with_suffix('.json')
            src=sha(Path(__file__))
            if jfile.exists():
                info=js(jfile)
                if info['sha']==sha(path) and info['source']==src and info['input']==digest:continue
            # 本次仅改变历史整图和十四项得分的对齐方法。已校验的同批量提取可复用。
            if jfile.exists() and info['source']==sha(HOME25/'extract25_batch6.py') and info['input']==digest and info['protocol']==PROTOCOL and info['sha']==sha(path):
                with np.load(path) as stored:
                    assert list(stored['images'])==ids
                    data={name:stored[name] for name in stored.files if name!='images'}
                hsh=info['Q']
            else:
                data,hsh=extract(model,s,k,ids,arr,dev)
            if k in SPLITS:
                # 保持每张图原有的 CPU 整图和十四项评分。浮点误差能使 0.5 附近的像素翻转。
                # 不按分数高低选择，所有既有图都使用同一历史来源。另存 GPU 版本做敏感性核查。
                with old(s,k) as f:
                    assert list(f['images'])==ids
                    for name,k0 in [('O_z14','zl'),('A3','za'),('R','zr')]:
                        data['replay_'+name]=data[name]
                        bad=np.flatnonzero(abs(data[name]-f[k0])>0.001)
                        if len(bad):
                            assert (s,k,name)==(27,'external','O_z14') and list(bad)==[613]
                            assert abs(float(f[k0][613])-js(HOME25/'edge25.json')[0]['cpu'])<1.e-6
                        data[name]=f[k0]
            err=validate(data,s,k,ids)
            np.savez_compressed(path,images=ids,**data)
            save(jfile,dict(sha=sha(path),input=digest,source=src,protocol=PROTOCOL,seed=s,n=len(ids),Q=hsh,old=err,empty={q:int(data[q+'_empty'].sum()) for q in hsh},models=js(ARC/'features'/f'weight_{s}.json')['hashes']))
            print(s,k,len(ids),max(err.values()),time.ctime(),flush=True)
        del model
    print('PASS extraction',time.ctime())
