"""按论文算法4-2重放唯一的原编码器门控分支和定位器，提取病灶及软环带。"""
from pathlib import Path
import sys,os
HOME=Path(__file__).resolve().parent
WORK=Path(os.getenv("BASE_WORK",HOME.parent))
V=WORK/'validation1214'
DATA=Path(os.getenv('BASE_ARCHIVE','private/archives'))
ROOT=DATA/'Mamba论文_两组跨主干迁移实验归档'
os.environ.update(T15ARC=str(DATA/'Mamba论文_会后补充实验归档_1215/01_实验原件/1214_正式补充实验/P0-P5_冻结主干与病灶感知汇聚'),T16TRANSFER=str(ROOT))
sys.path.insert(0,str(V/'aux16'))
from interfaces16 import *
import scan16
torch.set_num_threads(1);torch.set_num_interop_threads(1)
assert torch.cuda.is_available()
print(torch.__version__,torch.cuda.get_device_name(),name,flush=True)
feed=HOME/'features'/name;feed.mkdir(parents=True,exist_ok=True)
save(feed/'scan_check.json',scan16.validate())
scan16.activate(True)
tap,width,coarse=('E4',384,768) if name=='U-Net' else ('S2',80,160)
@torch.no_grad()
def run(s):
    start=time.monotonic()
    out=feed/str(s);out.mkdir(exist_ok=True)
    w=root/f'seed{s}'/'PTH'
    ep=next(w.glob('双分支*'));dp=next(w.glob('病灶*'))
    ck=torch.load(ep,weights_only=True,map_location='cpu')
    net=EncoderClassifier('gated');net.load_state_dict(ck['model_state_dict'],strict=True)
    net.eval().requires_grad_(False).cuda()
    dec=LocalMorphology(width//3,coarse//3,dynamic=True)
    dec.load_state_dict(torch.load(dp,weights_only=True,map_location='cpu'),strict=True)
    dec.eval().requires_grad_(False).cuda()
    # 与原生ResNet-18一致，取32×32处的双分支残差融合后特征，不取扫描前瓶颈。
    memo={}
    def keep(m,inp,y):memo['E']=y[0].clone()
    h=net.mixers[tap].register_forward_hook(keep)
    for k in ('train','val','test','external'):
        dest=out/(k+'.npz')
        if dest.exists() and dest.with_suffix('.json').exists():
            assert js(dest.with_suffix('.json'))['hash']==sha(dest)
            continue
        file=CACHE/(k+'_image.npy')
        check=js(file.with_suffix('.json'))
        assert check['digest']==sha(file) and ck['preprocessing']==check['prep']
        im=np.load(file,mmap_mode='r')
        ids=[v['image_id'] for v in ref(k)]
        assert len(set(ids))==len(im)==len(ids)
        batch=int(sys.argv[2])
        pack=defaultdict(list)
        for j in range(0,len(im),batch):
            x=torch.from_numpy(im[j:j+batch].copy()).unsqueeze(1).repeat(1,3,1,1).cuda()
            memo.clear()
            z,u,v,g=net.local_inputs(x)
            e=memo['E']; assert e.shape[1:]==(width,32,32)
            gray,valid=image_fields(x)
            # 采用原始区域评分工程的连续有效覆盖率，与此前导出的病灶特征逐项比对。
            q=dec.locate(u,v,g,gray).sigmoid()
            a=F.avg_pool2d(q*valid,2)
            vv=F.avg_pool2d(valid,2)
            ring=(F.max_pool2d(a,7,1,3)-F.max_pool2d(a,3,1,1)).clamp_min(0)*vv
            empty=ring.sum((2,3),keepdim=True)<1e-10
            ring=torch.where(empty,vv,ring)
            def pooled(w):
                weights=w/w.sum((2,3),keepdim=True).clamp_min(1e-12)
                return (e*weights).sum((2,3))
            lesion=pooled(a);ctx=pooled(ring)
            for col,tensor in [('x',torch.cat([lesion,lesion-ctx],1)),('z',z.flatten()),('fallback',empty.flatten()),('ring_mean',ctx)]:
                pack[col].append(tensor.cpu().numpy())
            if j%(40*batch)==0: print(name,s,k,j,len(im),round(time.monotonic()-start,1),flush=True)
        data={a:np.concatenate(b) for a,b in pack.items()}
        assert all(np.isfinite(val).all() for val in data.values())
        oldpath=OUT/'transfer'/name/str(s)/(k+'_features.npz')
        old=np.load(oldpath,allow_pickle=False)
        errs={a:float(np.abs(data[col]-old[a]).max()) for col,a in [('z','gated_global'),('x','gated_region')] if col=='z'}
        errs['lesion']=float(np.abs(data['x'][:,:width]-old['gated_region']).max())
        print('comparison',errs,flush=True)
        np.savez_compressed(dest,image_id=ids,**data)
        save(dest.with_suffix('.json'),dict(hash=sha(dest),inputs=check['digest'],encoder=sha(ep),decoder=sha(dp),manifest=sha(ORIG/'reference'/(k+'.csv')),tap=tap,dim=width*2,check=errs,n=len(ids),seconds=time.monotonic()-start))
    h.remove()
    print('DONE',name,s,flush=True)
for s in ([17,7,27] if name=='U-Net' else [17]):run(s)
