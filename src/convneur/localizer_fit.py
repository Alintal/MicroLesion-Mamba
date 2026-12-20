from collections import defaultdict
import random
import numpy as np
import torch
from torch.nn import functional as F
def inputs(data,ix):
    return [data[key][ix] for key in ("fine","spatial_u","spatial_context","gray")]


def horizontal(tokens):
    b,n,c=tokens.shape
    size=int(n**0.5)
    return tokens.reshape(b,size,size,c).flip(2).reshape_as(tokens)


def fit_decoder(module,data,seed):
    groups=defaultdict(list)
    for i,p in enumerate(data["ids"]):
        groups[p].append(i)
    rng=random.Random(seed)
    opt=torch.optim.AdamW(module.parameters(),lr=0.001,weight_decay=0.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=0.0001)
    history=[]
    for epoch in range(24):
        module.train()
        order=[rng.choice(groups[p]) for p in sorted(groups)]
        rng.shuffle(order)
        losses=[]
        for j in range(0,len(order),16):
            ix=order[j:j+16]
            fine,u,g,gray=inputs(data,ix)
            cover=data["coverage"][ix]
            if rng.random()<0.5:
                fine,u,g=map(horizontal,(fine,u,g))
                gray,cover=gray.flip(-1),cover.flip(-1)
            logits=module.locate(fine,u,g,gray)
            fg,bg=cover.split(1,dim=1)
            valid=fg+bg
            bce=(fg*F.softplus(-logits)+bg*F.softplus(logits)).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)
            q=logits.sigmoid()
            dice=(2*(fg*q).sum((1,2,3))+1)/((q*valid+fg).sum((1,2,3))+1)
            loss=(bce+1-dice).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite segmentation loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(),5)
            opt.step()
            losses.append(loss.detach().item())
        schedule.step()
        history.append(float(np.mean(losses)))
        if (epoch+1)%6==0:
            print("decoder",seed,epoch+1,round(history[-1],4),flush=True)
    return history
