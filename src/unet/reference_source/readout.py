"""Prespecified matched-region readout control. Inputs are the archived BUS-BRA splits."""
from pathlib import Path
from collections import Counter
import json
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path('src')
MORPH = BASE / 'morph'
sys.path.insert(0, str(MORPH))
from datasets import ManifestDataset, PreprocessConfig
from models.classifier import LesionMambaClassifier
from utils.checkpoint import load_checkpoint
from utils.io import sha256_file, read_json, read_csv, write_json, write_csv
from utils.metrics import aggregate_patients, metrics_from_rows, paired_bootstrap_difference, select_youden_threshold
from engine import seed_everything

MAN = BASE/'medmambaMAE/data/busbra'
HERE = Path(__file__).resolve().parent

def region(prob, valid):
    """Apply exactly the mask rule used by the frozen morphology readout."""
    prob = F.avg_pool2d(prob.float(),3,1,1)
    mask = (prob >= .5).float()*valid
    peak = (prob*valid).flatten(2).argmax(-1,keepdim=True)
    backup = torch.zeros_like(mask).flatten(2).scatter_(2,peak,1).reshape_as(mask)*valid
    return torch.where(mask.sum((2,3),keepdim=True)>0,mask,backup)

class Readout(nn.Module):
    """Convolve aligned gray, mask, and field of view. Retain lesion, ring and field responses."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.GroupNorm(3,12),nn.GELU(),
                                   nn.Conv2d(12,16,3,padding=1),nn.GroupNorm(4,16),nn.GELU())
        self.head=nn.Sequential(nn.Linear(48,16),nn.GELU(),nn.Linear(16,1))

    def forward(self,x):
        mask,valid=x[:,1:2],x[:,2:3]
        feats=self.encoder(x)
        ring=(F.max_pool2d(mask,7,1,3)-mask)*valid
        pooled=[(feats*s).sum((2,3))/s.sum((2,3)).clamp_min(1) for s in (mask,ring,valid)]
        return self.head(torch.cat(pooled,1))

def checkpoint(run,mode):
    ckfile=run/mode/'classifier.pth'
    assert sha256_file(ckfile)==read_json(run/mode/'result.json')['checkpoint_sha256']
    ck=load_checkpoint(ckfile)
    model=LesionMambaClassifier(dict(ck['config']['model'],backend='torch'))
    model.load_state_dict(ck['model_state_dict'])
    return model.modules_by_stage['3'].local_evidence.cuda().eval(),ck

@torch.no_grad()
def split_inputs(cache,split,module,ck,other=None):
    d=torch.load(cache/(split+'.pth'),weights_only=True,map_location='cpu')
    assert d['source_sha256']==ck['source_sha256']
    assert [r['image_id'] for r in read_csv(MAN/(split+'.csv'))]==d['image_ids']
    x=[]; target=[]; frozen=[]; masks=[]
    for i in range(0,len(d['ids']),32):
        ix=slice(i,i+32)
        fine,u,g,gray=[d[k][ix].cuda() for k in ('fine','spatial_u','spatial_context','gray')]
        v=(d['valid'][ix].cuda()>.5).float()
        prob=module.locate(fine,u,g,gray).sigmoid()
        m=region(prob,v)
        x.append(torch.cat((gray,m,v),1))
        desc=module.describe(prob,gray,v)
        assert torch.allclose(desc[:,0],(m.sum((1,2,3))/v.sum((1,2,3))),atol=1e-6)
        frozen.append(module.score(desc).cpu())
        if split=='train':
            active=region(d['coverage'][ix,:1].cuda(),v)
            target.append(torch.cat((gray,active,v),1))
        if other is not None:
            other_mask=region(other.locate(fine,u,g,gray).sigmoid(),v)
            masks.append(torch.cat((m,other_mask),1).cpu())
    return dict(x=torch.cat(x),target=torch.cat(target) if target else None,ids=d['ids'],
                images=d['image_ids'],y=d['labels'].float(),base=d['base'],b4=torch.cat(frozen),
                masks=torch.cat(masks) if masks else None)

def predictions(data,logits):
    rows=[dict(patient_id=p,image_id=k,label=int(y),probability=float(v)) for p,k,y,v in
          zip(data['ids'],data['images'],data['y'].flatten(),logits.sigmoid().cpu().flatten())]
    return rows,aggregate_patients(rows)

@torch.no_grad()
def infer(head,x):
    head.eval()
    return torch.cat([head(t).cpu() for t in x.split(32)])

def train(seed,trainset,val,out):
    head=Readout().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=.0001)
    count=Counter(trainset['ids'])
    weight=torch.tensor([.5/count[p] for p in trainset['ids']]*2,device='cuda')
    weight=weight/weight.mean()
    x=torch.cat((trainset['x'],trainset['target']))
    y=trainset['y'].cuda().repeat(2,1)
    best=None
    log=[]
    for ep in range(1,25):
        head.train()
        losses=[]
        for ix in torch.randperm(len(x),device='cuda').split(32):
            loss=(F.binary_cross_entropy_with_logits(head(x[ix]),y[ix],reduction='none').flatten()*weight[ix]).mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            losses.append(loss.item())
        sched.step()
        _,pt=predictions(val,val['base']+.5*infer(head,val['x']))
        m=metrics_from_rows(pt)
        key=(m['auroc'],-m['cross_entropy'])
        if best is None or key>best:
            best=key
            torch.save(dict(epoch=ep,seed=seed,state=head.state_dict(),threshold=select_youden_threshold(pt)),out/'best.pth')
        log.append(dict(epoch=ep,loss=float(np.mean(losses)),validation_auroc=m['auroc'],validation_ce=m['cross_entropy']))
        write_csv(out/'history.csv',log)
        if ep in (1,12,24):print(seed,ep,m['auroc'],flush=True)
    bestck=torch.load(out/'best.pth',weights_only=True)
    head.load_state_dict(bestck['state'])
    return head,bestck

def dice_analysis(test,ck,out):
    """Compare locked test masks to independent annotations after inference."""
    tracks=read_csv(MAN/'train_auxiliary_masks.csv')
    n=Counter(r['patient_id'] for r in tracks)
    pairs=sorted((float(r['occupancy']),1/n[r['patient_id']]) for r in tracks)
    cs=np.cumsum([v for _,v in pairs])
    cuts=[pairs[np.searchsorted(cs,q*cs[-1])][0] for q in (.25,.50)]
    occ={r['image_id']:float(r['occupancy']) for r in read_csv(MAN/'test_auxiliary_masks.csv')}
    ds=ManifestDataset(MAN/'test.csv',PreprocessConfig(**ck['preprocessing']),mask_manifest=MAN/'test_auxiliary_masks.csv')
    rows=[]
    for i,sample in enumerate(ds):
        assert sample['image_id']==test['images'][i]
        v=test['x'][i,2].cpu().bool()
        gt=(F.avg_pool2d(sample['mask_coverage'][:1],4)[0]>=.5)&v
        entry=dict(image_id=sample['image_id'],patient_id=sample['patient_id'],group=['low','middle','high'][int(np.searchsorted(cuts,occ[sample['image_id']],side='left'))],gt_cells=int(gt.sum()))
        for k,m in zip(('dynamic','equal'),test['masks'][i].bool()):
            den=int(m.sum()+gt.sum())
            entry[k]=2*int((m & gt).sum())/den if den else 1.
        rows.append(entry)
    write_csv(out/'dice_images.csv',rows)
    return {g:dict(n=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ('dynamic','equal')})
            for g in ('all','low','middle','high') if (rr:=[r for r in rows if g=='all' or r['group']==g])}

def run(seed):
    out=HERE/f'seed{seed}';out.mkdir(exist_ok=False)
    seed_everything(seed)
    cache=BASE/('seed7-replication/cache' if seed==7 else 'ch4-evidence.Yyjx3H55/multi-cache')
    runs=BASE/('seed7-replication/morph' if seed==7 else 'ch4-evidence.Yyjx3H55/morph-results/s17')
    mod,ck=checkpoint(runs,'morph_dynamic')
    static,sck=checkpoint(runs,'morph_static')
    assert ck['training']['seed']==sck['training']['seed']==seed and ck['source_sha256']==sck['source_sha256']
    trainset,val=[split_inputs(cache,s,mod,ck) for s in ('train','val')]
    assert len(set(trainset['ids']))==744 and len(set(val['ids']))==107 and not set(trainset['ids'])&set(val['ids'])
    head,best=train(seed,trainset,val,out)
    test=split_inputs(cache,'test',mod,ck,static)
    assert len(set(test['ids']))==213 and not set(test['ids'])&(set(trainset['ids'])|set(val['ids']))
    z=infer(head,test['x'])
    res=dict(seed=seed,source_a3=ck['source_sha256'],b4_sha256=sha256_file(runs/'morph_dynamic/classifier.pth'),
             cnn_sha256=sha256_file(out/'best.pth'),script_sha256=sha256_file(Path(__file__)),epoch=best['epoch'])
    pp={}
    for tag,logits,thr in [('cnn',test['base']+.5*z,best['threshold']),('b4',test['base']+.5*test['b4'],ck['threshold']),
                           ('cnn_local',z,.5),('b4_local',test['b4'],.5)]:
        im,pp[tag]=predictions(test,logits)
        write_csv(out/(tag+'_images.csv'),im);write_csv(out/(tag+'_patients.csv'),pp[tag])
        res[tag]=metrics_from_rows(pp[tag],thr)
    expected={17:.8248,7:.8313}[seed]
    assert round(res['b4']['auroc'],4)==expected
    res['b4_minus_cnn']=paired_bootstrap_difference(pp['cnn'],pp['b4'])
    res['dice']=dice_analysis(test,ck,out)
    write_json(out/'result.json',res)
    print('DONE',seed,res['cnn']['auroc'],res['b4_minus_cnn'],res['dice'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    for seed in map(int,sys.argv[1:]):run(seed)
