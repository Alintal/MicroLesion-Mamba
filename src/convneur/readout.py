from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from utils.io import write_csv
from utils.metrics import aggregate_patients, metrics_from_rows, select_youden_threshold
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
