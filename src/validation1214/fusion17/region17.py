"""用原始 A3 和第四章解码器重放 Q，补取软环带。无反向传播，不读人工标注。"""
from paths16 import *
from teacher16 import load_model,LocalMorphology,torch,image_fields,F
import scan16
import os
IMG=Path(os.environ.get('F17IMAGES',HERE.parent/'aux16'/'cache'))
def load_locator(s):
    cfg=verify_model(s,'A3')
    path=origin(s,'B4')
    assert sha(path)==cfg['hashes']['B4']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['source_sha256']==cfg['hashes']['A3']
    prefix='modules_by_stage.3.local_evidence.'
    loc=LocalMorphology(42,85,True)
    loc.load_state_dict({k[len(prefix):]:v for k,v in ck['model_state_dict'].items() if k.startswith(prefix)},strict=True)
    return loc.eval().requires_grad_(False)
@torch.no_grad()
def extract(s,dev):
    net=load_model(s,'A3',dev);loc=load_locator(s).to(dev)
    memo={}
    def hook(k):
        def put(mod,inputs,y):memo[k]=y
        return put
    # 同一次前向同时读出第二级卷积特征、双分支融合特征与原定位器的三个输入。
    for module,key in [(net.backbone.layer2,'pre'),(net.modules_by_stage['2'],'post'),
                       (net.modules_by_stage['2'].spatial_norm,'u2'),(net.modules_by_stage['3'].spatial_norm,'u3'),
                       (net.modules_by_stage['3'].spatial_mamba,'g3')]:
        module.register_forward_hook(hook(key))
    for k in SPLITS:
        path=CACHE/f'{s}_{k}.npz'
        if path.with_suffix('.json').is_file() and sha(path)==js(path.with_suffix('.json'))['sha256']:continue
        fp=IMG/(k+'_image.npy')
        assert sha(fp)==js(fp.with_suffix('.json'))['digest']
        arr=np.load(fp,mmap_mode='r')
        with old(s,k) as f:
            names=f['images'];want=f['A32O'];mass=f['mass_O'];za=f['za'];maps=f['map2_O'] if k!='train' else None
        assert list(names)==[t['image_id'] for t in ref(k)] and len(names)==len(arr)
        pack=defaultdict(list);err=defaultdict(float)
        for j in range(0,len(arr),6):
            ix=slice(j,j+6)
            x=torch.from_numpy(arr[ix].copy()).unsqueeze(1).expand(-1,3,-1,-1).contiguous().to(dev)
            memo.clear();z=net(x).flatten();gray,v=image_fields(x)
            q=loc.locate(memo['u2'],memo['u3'],memo['g3'],gray).sigmoid()*v
            total=q.sum((1,2,3))
            a=F.avg_pool2d(q,2);valid=F.avg_pool2d(v.float(),2)
            # 扩张尺度相减形成软环带。外侧距目标约 2–3 个特征单元，限制在有效视野内。
            ring=(F.max_pool2d(a,7,1,3)-F.max_pool2d(a,3,1,1)).clamp_min(0)*valid
            empty=ring.sum((2,3),keepdim=True)<1.e-10
            ring=torch.where(empty,valid,ring)
            norm=lambda t:t/t.sum((2,3),keepdim=True).clamp_min(1.e-12)
            w=norm(a);rs=norm(ring)
            assert torch.isfinite(w).all() and (total>0).all()
            def check(key,x,y):
                d=float(np.abs(x.cpu().numpy()-y).max());err[key]=max(d,err[key])
            check('pool_abs',(w*memo['post']).sum((2,3)),want[ix])
            check('mass_relative',total/torch.tensor(mass[ix],device=dev),1.)
            check('za_abs',z,za[ix])
            if maps is not None:check('map_abs',w[:,0],maps[ix])
            for name,t in dict(preS=(rs*memo['pre']).sum((2,3)),postS=(rs*memo['post']).sum((2,3)),
                         area=total/v.sum((1,2,3)),concentration=q.square().sum((1,2,3))/total,
                         fallback=empty.flatten(),q64=q[:,0]).items():pack[name].append(t.cpu().numpy())
        print(s,k,len(names),dict(err),time.ctime(),flush=True)
        assert err['pool_abs']<.001 and err['mass_relative']<.001 and err['map_abs']<.0001 and err['za_abs']<.001
        data={a:np.concatenate(b) for a,b in pack.items()}
        np.savez_compressed(path,images=names,**data)
        save(path.with_suffix('.json'),dict(sha256=sha(path),n=len(names),weight=sha(origin(s,'B4')),checks=dict(err),fallback=int(data['fallback'].sum())))
if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    print(torch.__version__,dev,time.ctime())
    if dev=='cuda':
        save(OUT/'kernel_check.json',scan16.validate());scan16.activate(True)
    for s in SEEDS:extract(s,dev)
