"""跨主干接口实测。各取两张固定训练图，用存档中的编码器和定位器产生 Q。
只检验前向、通道数、归一化权重以及反向可达性，不拟合分类头，不报新主干分类成绩。
"""
from paths16 import *
name=sys.argv[1]
assert name in ('U-Net','ConvNeur-M1')
root=Path(os.environ.get('T16TRANSFER',Path.home()/'Desktop'/'Mamba论文_两组跨主干迁移实验归档'))/name
src=root/'seed17'/'工程源码'
sys.path[:0]=[str(src/'encoder_source'),str(src),str(HERE.parent/'transfer_deps16')]
import torch
from torch.nn import functional as F
from network import EncoderClassifier
from models.local_morphology import LocalMorphology,image_fields
def one(s):
    w=root/f'seed{s}'/'PTH'
    ep=next(w.glob('双分支*'));dp=next(w.glob('病灶*'))
    ck=torch.load(ep,weights_only=True,map_location='cpu')
    assert ck['preprocessing']==js(ARC/'features'/'weight_17.json')['prep']
    a=EncoderClassifier('gated')
    a.load_state_dict(ck['model_state_dict'],strict=True);a.eval().requires_grad_(False)
    tap,width,coarse=('E4',384,768) if name=='U-Net' else ('S2',80,160)
    dec=LocalMorphology(width//3,coarse//3,dynamic=True)
    dec.load_state_dict(torch.load(dp,weights_only=True,map_location='cpu'),strict=True)
    dec.eval().requires_grad_(False)
    holder=[]
    def capture(m,args,out):holder.append(out[0])
    hook=a.mixers[tap].register_forward_hook(capture)
    # 冻结教师和学生初值相同，此处取一次特征，阻断经定位器的梯度。
    a.mixers[tap].branch_gate.requires_grad_(True)
    ids=[0,2];x=torch.from_numpy(np.load(CACHE/'train_image.npy',mmap_mode='r')[ids]).unsqueeze(1).repeat(1,3,1,1)
    z,u,v,g=a.local_inputs(x);hook.remove()
    with torch.no_grad():
        gray,valid=image_fields(x)
        q=dec.locate(u.detach(),v.detach(),g.detach(),gray).sigmoid()*valid
        wt=F.avg_pool2d(q,2);wt=wt/wt.sum((2,3),keepdim=True)
    f=holder[0];h=(f*wt).sum((2,3))
    assert f.shape==(2,width,32,32) and h.shape==(2,width) and torch.isfinite(h).all()
    # 对汇聚向量各分量求和的梯度应逐通道等于位置权重。不是分类损失，不改变任何权重。
    grad=torch.autograd.grad(h.sum(),[f,*a.mixers[tap].branch_gate.parameters()])
    err=(grad[0]-wt).abs().max().item();gn=sum(v.norm().item() for v in grad[1:])
    assert err<1e-6 and np.isfinite(gn) and gn>0
    print(name,s,tap,f.shape,h.shape,err,gn,flush=True)
    return dict(network=name,seed=s,stage=tap,width=width,grid=32,n=len(ids),head_width=h.shape[1],gradient_error=err,gate_gradient_norm=gn,model_hash=sha(ep),decoder_hash=sha(dp),src_hash=sha(src/'encoder_source'/'network.py'))
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    tab(SUM/f'09_{name}_单批接口梯度核验.csv',[one(s) for s in (SEEDS if name=='U-Net' else [17])])
