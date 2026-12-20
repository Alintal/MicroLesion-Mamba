"""生成冻结教师的图像依赖权重。整个分类路径不打开人工掩膜。三次配对使用同一训练视图。
val/test/external 使用已锁定的原预测权重。校验训练图像、原网络和独立定位器，以及池化后的向量。
"""
from paths16 import *
import torch
from torch import nn
from torch.nn import functional as F
from mask_data import PreprocessConfig,ImagePreprocessor
from utils.checkpoint import restore_model
from local_morphology import image_fields,LocalMorphology
# MatchedDecoder 与原工程同名类完全同构，独立定义以免引入 GPU 训练脚本和绝对路径。
class MatchedDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        def adapter(dim,width):return nn.Sequential(nn.Linear(dim,width,bias=False),nn.LayerNorm(width))
        self.fine=adapter(128,42);self.coarse=adapter(256,85);self.context=nn.Linear(256,85,bias=False)
        self.local=LocalMorphology(42,85,True)
    def forward(self,fine,coarse,gray):
        return self.local.locate(self.fine(fine),self.coarse(coarse),self.context(coarse),gray)
def xfile(k):return CACHE/(k+'_image.npy')
def gray_cache():
    # 只在工作目录暂存标准化灰度，不复制到交付目录。重放时从原数据清单重建。
    pp=js(ARC/'features'/'weight_17.json')['prep']
    prep=ImagePreprocessor(PreprocessConfig(**pp))
    for k in SPLITS:
        p=xfile(k);src=imdata(k);r=ref(k)
        assert [(x['image_id'],x['patient_id'],x['file_sha256'],x['label']) for x in src]==[(x['image_id'],x['patient_id'],x['file_sha256'],x['label']) for x in r]
        if p.with_suffix('.json').exists() and p.exists():
            assert sha(p)==js(p.with_suffix('.json'))['digest'];continue
        a=np.lib.format.open_memmap(p,mode='w+',dtype='f',shape=(len(r),256,256))
        for i,row in enumerate(src):
            assert sha(row['image_path'])==row['file_sha256']
            a[i]=prep(row['image_path'])[0].numpy()
        a.flush();del a
        save(p.with_suffix('.json'),dict(n=len(src),prep=pp,digest=sha(p)))
        print('IMAGES',k,len(src),time.ctime(),flush=True)
def to_layer2(b,x):return b.layer2(b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x))))))
def load_model(seed,kind,dev):
    cfg=verify_model(seed,kind)
    a,c=restore_model(origin(seed,kind),dev,backend='torch')
    assert c['preprocessing']==cfg['prep']==js(ARC/'features'/'weight_17.json')['prep']
    assert c['config']['training']['seed']==seed and a.config.stages==([2,3] if kind=='A3' else [])
    return a.eval().requires_grad_(False)
def weightfile(s,k):return CACHE/f'{s}_{k}_Q.npz'
@torch.no_grad()
def generate(s,k,dev='cpu'):
    path=weightfile(s,k)
    if path.with_suffix('.json').exists():
        assert sha(path)==js(path.with_suffix('.json'))['digest'];return
    net=load_model(s,k,dev);b=net.backbone
    decfile=ORIG/'runs'/f'pair{s}'/k/'matched_decoder.pth'
    assert sha(decfile)==js(ARC/'features'/f'weight_{s}.json')['hashes']['dec_'+k]
    state=torch.load(decfile,weights_only=True,map_location='cpu')
    assert state['kind']==k and state['seed']==s and state['audit']['sha256']==sha(origin(s,k))
    dec=MatchedDecoder();dec.load_state_dict(state['decoder'],strict=True);dec.eval().requires_grad_(False).to(dev)
    ids=sampled(s);imgs=np.load(xfile('train'),mmap_mode='r')
    maps=[];check=[];tic=time.monotonic()
    with old(s,'train') as f:target=f[k+'2D'][ids]
    for off in range(0,len(ids),4):
        ix=ids[off:off+4]
        x=torch.from_numpy(imgs[ix]).unsqueeze(1).expand(-1,3,-1,-1).contiguous().to(dev)
        f2=to_layer2(b,x)
        if k=='A3':f2=net.modules_by_stage['2'](f2)
        f3=b.layer3(f2)
        if k=='A3':f3=net.modules_by_stage['3'](f3)
        gray,v=image_fields(x)
        q=dec(f2.flatten(2).transpose(1,2),f3.flatten(2).transpose(1,2),gray).sigmoid()*v
        w=F.avg_pool2d(q,2);w=w/w.sum((2,3),keepdim=True).clamp_min(1.e-12)
        check.append(np.abs((w*f2).sum((2,3)).cpu().numpy()-target[off:off+len(ix)]).max())
        maps.append(w[:,0].cpu().numpy())
        if off%200==0:print(s,k,off+len(ix),max(check),round(time.monotonic()-tic,2),flush=True)
    assert max(check)<.001,(s,k,max(check))
    maps=np.concatenate(maps)
    assert (maps>=0).all() and np.max(abs(maps.sum((1,2))-1))<.00001
    np.savez_compressed(path,ids=ids,q=maps)
    save(path.with_suffix('.json'),dict(digest=sha(path),source=sha(decfile),network=sha(origin(s,k)),max_error=float(max(check)),n=len(ids),device=dev))
    print('MATCHED',s,k,len(ids),time.ctime(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    gray_cache()
    for s in SEEDS:
        for k in KINDS:generate(s,k)
