"""沿用 train_local_morphology.fit_decoder 的患者抽样、24 轮调度及逐图定位损失。"""
from collections import defaultdict
import random
import numpy as np
import torch
from torch.nn import functional as F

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
        # 每轮每位患者抽一幅图，减小多视图患者在定位损失中的权重。
        order=[rng.choice(groups[p]) for p in sorted(groups)]
        rng.shuffle(order)
        losses=[]
        for j in range(0,len(order),16):
            ix=order[j:j+16]
            fine,u,gray=(data[key][ix] for key in ("fine","coarse","gray"))
            cover=data["coverage"][ix]
            if rng.random()<0.5:
                fine,u=map(horizontal,(fine,u))
                gray,cover=gray.flip(-1),cover.flip(-1)
            logits=module(fine,u,gray)
            # 人工掩膜和有效背景的软覆盖比例只用于训练监督。BCE 对定位分数 S 计算，软 Dice 对 Q 计算。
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
