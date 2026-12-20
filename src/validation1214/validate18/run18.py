"""只使用封存模型和图像的新队列推理。诊断表和真值掩膜由独立分析程序读取。"""
from pathlib import Path
import sys,os,time
H=Path(__file__).parent.resolve()
B=Path(os.environ.get('ROOT17',H.parent/'17_冻结A3与Q的融合小试'))
sys.path.insert(0,str(B))
from paths16 import *
from teacher16 import load_model,MatchedDecoder,ImagePreprocessor,PreprocessConfig,torch,image_fields,F
from region17 import load_locator,scan16
from mask_data import decoded_hash
from fusion17 import predict
from scipy.special import expit
I=H/'incoming';D=H/'frozen';D.mkdir(exist_ok=True)
assert B.resolve()==HERE.resolve()
def set_up():
    # 与三份 BUS-BRA 清单、BUSI 和新队列内部按文件及解码灰度双重查重。
    older=[r for k in SPLITS for r in ref(k)]
    sha0={r['file_sha256'] for r in older};px0={r['pixel_sha256'] for r in older}
    seen={};clean=[];drop=[]
    for r in sorted(rows(I/'candidates.csv'),key=lambda v:v['image_id']):
        p=I/'images'/r['image_id'];v=decoded_hash(p)
        assert sha(p)==r['file_sha256']
        r.update(pixel_sha256=v)
        if r['file_sha256'] in sha0 or v in px0:drop.append(dict(r,why='existing'))
        elif v in seen:drop.append(dict(r,why=seen[v]))
        else:
            clean.append(r);seen[v]=r['image_id']
    tab(D/'inputs.csv',clean);save(D/'exclusions.json',dict(excluded=drop,previous=len(older)))
    ss={}
    for s in SEEDS:
        lock=js(B/'results'/str(s)/'lock.json');logs=js(B/'results'/'evaluation.json')
        assert logs['locked'][str(s)]==sha(B/'results'/str(s)/'lock.json')
        t=lock['threshold']
        heads={j:js(B/'results'/str(s)/j/'reference.json') for j in ('R','A3','O')}
        assert all(g['source']==sha(B/'reference17.py') and g['protocol']==sha(B/'protocolC.txt') for g in heads.values())
        assert lock['read']['post']==heads['O']['read']['ring']
        th={j:t[j] for j in ['R','A3','B4']}
        for tag,h in heads.items():
            for n in ['inside','globalref','ring']:th[tag+'_'+n]=h['threshold'][n]
        assert abs(th['O_ring']-t['Ring_half'])<1e-8
        ss[str(s)]=dict(weight=js(ARC/'features'/f'weight_{s}.json')['hashes'],th=th,
             heads={j:sha(B/'results'/str(s)/j/'reference.json') for j in heads},lock=logs['locked'][str(s)])
    obj=dict(protocol=sha(H/'protocol18.txt'),script=sha(Path(__file__)),manifest=sha(D/'inputs.csv'),n=len(clean),
             archive=sha(I/'tcia.zip'),sheet=sha(I/'tcia.xlsx'),cuts=js(ARC/'output'/'17'/'lock.json')['cuts'],models=ss)
    if (D/'lock.json').exists():assert obj==js(D/'lock.json')
    else:save(D/'lock.json',obj)
    print('locked before inference',len(clean),len(drop),sha(D/'lock.json'),time.ctime())
def make_matched(s,tag,dev):
    path=ORIG/'runs'/f'pair{s}'/tag/'matched_decoder.pth'
    assert sha(path)==js(ARC/'features'/f'weight_{s}.json')['hashes']['dec_'+tag]
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['kind']==tag and ck['seed']==s and ck['audit']['sha256']==sha(origin(s,tag))
    dec=MatchedDecoder();dec.load_state_dict(ck['decoder'],strict=True)
    return dec.eval().requires_grad_(False).to(dev)
def spatial(q,f2,v):
    # q 已按有效视野裁切；小试 C 同一算式。S 为外环均值，G 为整图均值。
    raw=F.avg_pool2d(q,2);valid=F.avg_pool2d(v.float(),2)
    ring=(F.max_pool2d(raw,7,1,3)-F.max_pool2d(raw,3,1,1)).clamp_min(0)*valid
    empty=ring.sum((2,3),keepdim=True)<1.e-10
    ring=torch.where(empty,valid,ring)
    read=lambda a:((a/a.sum((2,3),keepdim=True).clamp_min(1.e-12))*f2).sum((2,3))
    return read(raw),read(ring),f2.mean((2,3)),empty.flatten()
class Freeze:
    def __init__(self,s,dev):
        self.dev=dev;self.s=s
        self.nets={k:load_model(s,k,dev) for k in ['R','A3']}
        self.loc=load_locator(s).to(dev)
        self.matched={k:make_matched(s,k,dev) for k in ['R','A3']}
        self.heads={tag:js(B/'results'/str(s)/tag/'reference.json')['read'] for tag in ['O','R','A3']}
        self.memo={}
        def store(tag):
            def capture(m,inp,out):self.memo[tag]=out
            return capture
        for tag,net in self.nets.items():
            for st in (2,3):
                block=getattr(net.backbone,'layer'+str(st)) if tag=='R' else net.modules_by_stage[str(st)]
                block.register_forward_hook(store(tag+str(st)))
                if tag=='A3':
                    block.spatial_norm.register_forward_hook(store('u'+str(st)))
                    if st==3:block.spatial_mamba.register_forward_hook(store('g3'))
        assert all(not param.requires_grad for net in [*self.nets.values(),*self.matched.values(),self.loc] for param in net.parameters())
    @torch.no_grad()
    def apply(self,arr):
        ans=defaultdict(list)
        for start in range(0,len(arr),6):
            x=torch.from_numpy(arr[start:start+6].copy()).unsqueeze(1).expand(-1,3,-1,-1).contiguous().to(self.dev)
            memo=self.memo;memo.clear()
            base={k:m(x).flatten() for k,m in self.nets.items()}
            gray,v=image_fields(x);values={k:z for k,z in base.items()}
            for tag in ['O','A3','R']:
                b='A3' if tag=='O' else tag
                f2=memo[b+'2'];f3=memo[b+'3']
                if tag=='O':
                    loc=self.loc;q=loc.locate(memo['u2'],memo['u3'],memo['g3'],gray).sigmoid()
                else:
                    dec=self.matched[tag];loc=dec.local
                    q=dec(f2.flatten(2).transpose(1,2),f3.flatten(2).transpose(1,2),gray).sigmoid()
                # 旧十四项使用原解码器输出和原视野；仅特征汇聚前将概率图乘有效视野。
                m=loc.binary_mask(q,v);f14=loc.from_mask(m,gray,v)
                L,S,G,fallback=spatial(q*v,f2,v)
                values.update({tag+'_14':loc.score(f14).flatten(),tag+'_L':L,tag+'_S':S,tag+'_G':G,tag+'_fallback':fallback,tag+'_Q':q[:,0]*v[:,0],tag+'_M':m[:,0].byte(),tag+'_values':f14})
            for k,t in values.items():ans[k].append(t.cpu().numpy())
        raw={k:np.concatenate(v) for k,v in ans.items()}
        logits={k:raw[k].astype(float) for k in ['R','A3']}
        for tag in ['O','A3','R']:
            base=logits['R' if tag=='R' else 'A3']+.5*raw[tag+'_14'].astype(float)
            if tag=='O':logits['B4']=base
            L,S,G=[raw[tag+'_'+j].astype(float) for j in ['L','S','G']]
            for name,feat in [('inside',L),('globalref',np.c_[L,L-G]),('ring',np.c_[L,L-S])]:
                r=predict(feat,self.heads[tag][name])
                logits[tag+'_'+name]=base+.5*r
                raw[tag+'_r_'+name]=r
        return raw,logits
def run():
    set_up()
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':save(D/'kernel.json',scan16.validate());scan16.activate(True)
    print('environment',dev,torch.__version__,time.ctime())
    inp=rows(D/'inputs.csv')
    prep=ImagePreprocessor(PreprocessConfig(**js(ARC/'features'/'weight_17.json')['prep']))
    arr=np.stack([prep(I/'images'/r['image_id'])[0].numpy() for r in inp])
    audit={}
    # 先在既有样本中按预定间隔取 24 张做接口一致性核对；新队列从不参与调参或改阈值。
    previous=Path(os.environ.get('F17IMAGES',H.parent/'aux16'/'cache'))/'test_image.npy'
    assert sha(previous)==js(previous.with_suffix('.json'))['digest']
    oldx=np.load(previous,mmap_mode='r')
    ix=np.arange(0,len(oldx),16)
    for s in SEEDS:
        model=Freeze(s,dev)
        _,zs=model.apply(oldx[ix])
        oldsrc=B/'results'/str(s)
        a,b=[rows(oldsrc/f'test_{j}.csv') for j in ['predictions','reference']]
        errs={}
        for name,z in zs.items():
            data=a if name in ['R','A3','B4'] else b
            target=np.array([float(data[i]['p_'+name]) for i in ix])
            errs[name]=float(max(abs(expit(z)-target)))
        print('prior parity',s,len(ix),max(errs.values()),max(errs,key=errs.get),time.ctime())
        audit[str(s)]=errs
        assert max(errs.values())<.001,errs
        raw,zs=model.apply(arr)
        assert all(np.isfinite(v).all() for v in zs.values())
        assert set(zs)==set(js(D/'lock.json')['models'][str(s)]['th'])
        np.savez_compressed(D/f'raw_{s}.npz',**raw)
        tab(D/f'pred_{s}.csv',[dict(image_id=r['image_id'],**{j:float(expit(z[i])) for j,z in zs.items()}) for i,r in enumerate(inp)])
        del model
        print('frozen predictions',s,len(inp),time.ctime())
    save(D/'sealed.json',dict(utc=time.time(),lock=sha(D/'lock.json'),parity=audit,
        hashes={p.name:sha(p) for p in list(D.glob('raw_*.npz'))+list(D.glob('pred_*.csv'))}))
if __name__=='__main__':run()
