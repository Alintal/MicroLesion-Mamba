"""原始 R 与 A3 的同接口定位对照。训练与验证阶段均不引用测试集。"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import hashlib,sys,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from engine import seed_everything
from utils.checkpoint import restore_model
from utils.io import read_json,write_json,write_csv,sha256_file,read_csv
from utils.metrics import aggregate_patients,metrics_from_rows,select_youden_threshold
from mask_data import PreprocessConfig,ManifestDataset,validate_manifests
from local_morphology import LocalMorphology,image_fields
from decoder_training import fit_decoder

ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT.parent
DATA=HOME/'medmambaMAE/data/busbra'
DEVICE='cuda'

def original(kind,seed):
    if kind not in ('R','A3'):raise ValueError(kind)
    name='A3_parallel_gated' if kind=='A3' else 'carrier'
    if seed==17:return HOME/'medmambaMAE/runs'/(name+'_seed17')/'best.pth'
    if seed==27 and kind=='R':return ROOT/'formal/R_27/best.pth'
    return HOME/f'seed{seed}-replication/runs'/name/'best.pth'

class MatchedDecoder(nn.Module):
    """两组均读取各阶段处理完成后的特征，构造等容量的可训练投影。

    R 读取 layer2/3，A3 读取双分支残差输出。128→42 供细网格，256→85
    的两个独立映射供粗尺度信息及选核。这里没有使用论文原 B4 的扫描中间量，
    因此该对照的 A3 端也必须单独训练定位器，不能把对照结果记在 B4 名下。
    """
    def __init__(self):
        super().__init__()
        def adapter(dim,width):
            return nn.Sequential(nn.Linear(dim,width,bias=False),nn.LayerNorm(width))
        self.fine=adapter(128,42)
        self.coarse=adapter(256,85)
        self.context=nn.Linear(256,85,bias=False)
        self.local=LocalMorphology(42,85,True)

    def forward(self,fine,coarse,gray):
        return self.local.locate(self.fine(fine),self.coarse(coarse),self.context(coarse),gray)

@torch.no_grad()
def extract(kind,seed):
    path=original(kind,seed)
    source=sha256_file(path)
    assert source==read_json(path.parent/'inference.json')['checkpoint_sha256']
    model,ck=restore_model(path,DEVICE,backend='torch')
    assert ck['config']['training']['seed']==seed
    assert model.config.stages==([2,3] if kind=='A3' else [])
    model.eval().requires_grad_(False)
    cache={}
    # 从同一次前向中拿到整图分数和两级输出，两个主干互不借用特征或掩膜。
    def hook(key):
        def capture(module,inp,out):
            cache[key]=out.flatten(2).transpose(1,2).contiguous()
        return capture
    hooks=[]
    for i,k in [(2,'fine'),(3,'coarse')]:
        m=model.modules_by_stage[str(i)] if kind=='A3' else getattr(model.backbone,f'layer{i}')
        hooks.append(m.register_forward_hook(hook(k)))
    ds={k:ManifestDataset(DATA/(k+'.csv'),PreprocessConfig(**ck['preprocessing']),
                         mask_manifest=DATA/'train_auxiliary_masks.csv' if k=='train' else None)
        for k in ('train','val')}
    audits=validate_manifests(ds)
    result={}
    for split,dataset in ds.items():
        assert audits[split]==ck['data_fingerprints'][split]
        out=defaultdict(list)
        for batch in DataLoader(dataset,batch_size=8,shuffle=False):
            x=batch['image'].cuda()
            cache.clear()
            z=model(x)
            assert cache['fine'].shape[1:]==(1024,128) and cache['coarse'].shape[1:]==(256,256)
            gray,valid=image_fields(x)
            for k,v in dict(**cache,gray=gray,valid=valid,base=z.cpu(),labels=batch['label']).items():
                out[k].append(v)
            if split=='train':
                out['coverage'].append(F.avg_pool2d(batch['mask_coverage'].cuda(),4))
            else: assert 'mask_coverage' not in batch
        result[split]={k:torch.cat(v) for k,v in out.items()}
        result[split].update(ids=[r['patient_id'] for r in dataset.rows],images=[r['image_id'] for r in dataset.rows])
    for h in hooks:h.remove()
    assert not set(result['train']['ids'])&set(result['val']['ids'])
    assert all(p.grad is None for p in model.parameters())
    return result,dict(sha256=source,mask_sha256=ds['train'].mask_content_sha256,split=audits)

@torch.no_grad()
def measure(net,data):
    net.eval()
    values=[]
    for i in range(0,len(data['ids']),32):
        ix=slice(i,i+32)
        q=net(*(data[k][ix] for k in ('fine','coarse','gray'))).sigmoid()
        values.append(net.local.describe(q,data['gray'][ix],data['valid'][ix]).cpu())
    feats=torch.cat(values)
    assert torch.isfinite(feats).all()
    return feats

def score_rows(data,logits):
    return aggregate_patients([dict(patient_id=pid,label=int(y),probability=float(p))
        for pid,y,p in zip(data['ids'],data['labels'].flatten(),logits.flatten().sigmoid())])

def fit_head(x,y,ids,seed):
    # 每名患者合计权重为 1，同一图预测区和标注区各一半，仅用训练样本估计尺度及系数。
    ct=Counter(ids)
    weights=np.tile([0.5/ct[p] for p in ids],2)
    scaler=StandardScaler().fit(x,sample_weight=weights)
    lr=LogisticRegression(C=0.3,max_iter=1000,random_state=seed).fit(
        scaler.transform(x),np.tile(y,2),sample_weight=weights)
    assert lr.n_iter_[0]<1000
    return scaler,lr

def compare(kind,seed,out):
    start=time.monotonic()
    folder=out/kind
    folder.mkdir()
    raw,audit=extract(kind,seed)
    tr,val=raw['train'],raw['val']
    print('FEATURES_READY',kind,seed,round(time.monotonic()-start,2),flush=True)
    seed_everything(seed)
    model=MatchedDecoder().cuda()
    init=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in model.parameters())).hexdigest()
    losses=fit_decoder(model,tr,seed)
    xpred=measure(model,tr)
    xtrue=model.local.describe(tr['coverage'][:,:1],tr['gray'],tr['valid']).cpu()
    x=torch.cat([xpred,xtrue]).numpy()
    y=tr['labels'].numpy().ravel()
    xv=measure(model,val)
    rows=score_rows(val,val['base'])
    assert len(rows)==107
    write_csv(folder/'base.csv',rows)
    summary={'raw':metrics_from_rows(rows)}
    scaled={}
    for subset,cols in {'size':range(3),'shape':range(8),'echo':range(8,14),
                        'no_outer':[i for i in range(14) if i not in (10,12)],'all14':range(14)}.items():
        ix=list(cols)
        z,lr=fit_head(x[:,ix],y,tr['ids'],seed)
        local=torch.tensor(lr.decision_function(z.transform(xv.numpy()[:,ix])),dtype=torch.float32).reshape(-1,1)
        if subset=='all14':
            lm=model.local
            for dest,v in zip((lm.feature_mean,lm.feature_scale,lm.coefficient,lm.intercept),
                              (z.mean_,z.scale_,lr.coef_[0],lr.intercept_[0])):
                dest.copy_(torch.as_tensor(v,dtype=dest.dtype,device=dest.device))
            actual=lm.score(xv.cuda()).cpu()
            torch.testing.assert_close(actual,local,atol=2e-5,rtol=1e-5)
            local=actual
        merged=val['base']+0.5*local
        r=score_rows(val,merged)
        summary[subset]=metrics_from_rows(r,select_youden_threshold(r))
        scaled[subset]=dict(columns=ix,means=z.mean_.tolist(),scales=z.scale_.tolist(),coef=lr.coef_[0].tolist(),bias=lr.intercept_[0])
        write_csv(folder/(subset+'.csv'),r)
    write_json(folder/'coefficients.json',scaled)
    torch.save(dict(decoder=model.cpu().state_dict(),trainable_params=sum(p.numel() for p in model.parameters()),
                    audit=audit,kind=kind,seed=seed,scope='matched_stage_output_only',epochs=24),
               folder/'matched_decoder.pth')
    np.savez_compressed(folder/'measurements.npz',X=x,labels=y,val=xv.numpy(),train_ids=tr['ids'],val_ids=val['ids'],
                images=val['images'],base=val['base'].numpy(),truth=val['labels'].numpy())
    stats=dict(results=summary,seconds=time.monotonic()-start,training_loss=losses,
               init=init,seed=seed,source=audit,scope='development_validation_only')
    write_json(folder/'summary.json',stats)
    print('MATCHED_OK',kind,seed,summary['raw']['auroc'],summary['all14']['auroc'],flush=True)
    return stats

if __name__=='__main__':
    tag=sys.argv[1]
    seed=int(sys.argv[2])
    assert tag.isalnum() and seed in (7,17,27)
    out=ROOT/'runs'/tag
    out.mkdir(exist_ok=False)
    r=compare('R',seed,out)
    a=compare('A3',seed,out)
    assert r['init']==a['init'] and r['source']['split']==a['source']['split']
    assert r['source']['mask_sha256']==a['source']['mask_sha256']
    (out/'SUCCESS').write_text('validation only')
