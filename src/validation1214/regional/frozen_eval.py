"""正式补充实验的统一评价。只对验证/测试阶段的图像推理，训练标签与人工区域仅用于训练评分器。"""
import os,sys,hashlib,time,math,collections
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from collections import Counter,defaultdict
from utils.io import read_csv,read_json,write_csv,write_json,sha256_file
from utils.checkpoint import restore_model
from utils.metrics import metrics_from_rows,select_youden_threshold,aggregate_patients
from engine import seed_everything,predict_rows
from mask_data import ManifestDataset,PreprocessConfig,ImagePreprocessor
from paired_local import HOME,ROOT,DATA,original,MatchedDecoder,fit_head
from local_morphology import LocalMorphology,image_fields
from robustness import variants
from sklearn.metrics import roc_auc_score
EXT=DATA.parent/'busi'
SPLITS={'train':DATA/'train.csv','val':DATA/'val.csv','test':DATA/'test.csv','external':EXT/'external.csv'}
COUNTS={'train':1303,'val':191,'test':381,'external':645}
def annotations(k):
    paths=EXT/'auxiliary_masks.csv' if k=='external' else DATA/(k+'_auxiliary_masks.csv')
    rows=read_csv(paths)
    return {v['image_id']:v for v in rows}
def cut():
    tr=list(annotations('train').values())
    ct=Counter(i['patient_id'] for i in tr)
    assert len(ct)==744 and len(tr)==1303
    # 每名患者总权重为 1，经验分位点取达到该累计权重的首个面积占比。
    tr.sort(key=lambda v:float(v['occupancy']))
    w=np.array([1/ct[v['patient_id']] for v in tr])
    return [float(tr[np.searchsorted(w.cumsum(),744*f-1e-9)]['occupancy']) for f in (.25,.5)]
CUT=cut()
def group(v):
    return 'low' if v<=CUT[0] else ('mid' if v<=CUT[1] else 'high')
def dataset(k,pp):
    d=ManifestDataset(SPLITS[k],PreprocessConfig(**pp),mask_manifest=(DATA/'train_auxiliary_masks.csv' if k=='train' else None))
    assert len(d)==COUNTS[k]
    assert len(set(v['image_id'] for v in d.rows))==len(d)
    assert all(sha256_file(v['image_path'])==v['file_sha256'] for v in d.rows)
    if k=='external':assert all(not v['patient_id'] for v in d.rows)
    return d
def col(rows):return [int(row['label']) for row in rows]
def mask_for_eval(k,ds):
    # 仅在推理完成后读真值，用同一缩放补边规则计算 64×64 的标注面积覆盖。绝不回送模型。
    ann=annotations(k)
    t=ImagePreprocessor(PreprocessConfig(**read_json(DATA/'preprocessing.json')['preprocessing']))
    out=[]
    for row in ds.rows:
        a=ann[row['image_id']]
        paths=[SPLITS[k].parent/x.strip() for x in a['mask_paths'].split(';') if x.strip()]
        assert paths
        _,cover=t(row['image_path'],paths)
        out.append(F.avg_pool2d(cover[:1],4))
    return torch.stack(out)
def records(ds,prob):
    assert len(ds)==len(prob) and np.isfinite(prob).all()
    return [dict(image_id=v['image_id'],patient_id=v['patient_id'],label=int(v['label']),probability=float(p)) for v,p in zip(ds.rows,prob)]
def output(root,seed,k,method,rows,threshold):
    ann=annotations(k)
    for v in rows:
        v['occupancy']=float(ann[v['image_id']]['occupancy'])
        v['stratum']=group(v['occupancy'])
    out=root/k/method
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'images.csv',rows)
    result=[]
    if k!='external':
        pat=aggregate_patients(rows)
        assert len(pat)==(107 if k=='val' else 213)
        write_csv(out/'patients.csv',pat)
        result.append(dict(seed=seed,split=k,method=method,unit='patient',stratum='all',**metrics_from_rows(pat,threshold)))
    for h in ['all','low','mid','high']:
        rs=[v for v in rows if h=='all' or v['stratum']==h]
        if k=='test' and h=='low':
            assert len(rs)==104 and sum(col(rs))==11 and len(set(v['patient_id'] for v in rs))==67
        if not rs:continue
        result.append(dict(seed=seed,split=k,method=method,unit='image',stratum=h,**metrics_from_rows(rs,threshold)))
    write_csv(out/'metrics.csv',result)
    return result
def source(seed):
    base=HOME/('ch4-evidence.Yyjx3H55' if seed==17 else f'seed{seed}-replication')
    return base,base/('morph-results/s17' if seed==17 else 'morph')/'morph_dynamic'
def localnet(seed):
    base,stored=source(seed)
    path=stored/'classifier.pth'
    inf=read_json(stored/'inference.json')
    assert sha256_file(path)==inf['checkpoint_sha256']
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['source_sha256']==sha256_file(original('A3',seed))
    prefix='modules_by_stage.3.local_evidence.'
    net=LocalMorphology(42,85,True)
    net.load_state_dict({k[len(prefix):]:v for k,v in ck['model_state_dict'].items() if k.startswith(prefix)},strict=True)
    return net.eval().cuda(),inf
def pool(feature,mask):
    # 按病灶在 2×2 子格内的覆盖比例投影到第二阶段，不丢弃只覆盖一小部分的格子。
    w=F.avg_pool2d(mask,2)
    assert (w.sum((2,3))>0).all()
    return (feature*w).sum((2,3))/w.sum((2,3))
@torch.inference_mode()
def representation(kind,seed,k,matched=False):
    path=original(kind,seed)
    assert sha256_file(path)==read_json(path.parent/'inference.json')['checkpoint_sha256']
    base,ck=restore_model(path,'cuda',backend='torch')
    assert ck['config']['training']['seed']==seed
    if matched:
        obj=torch.load(ROOT/'runs'/f'pair{seed}'/kind/'matched_decoder.pth',weights_only=True,map_location='cpu')
        assert obj['audit']['sha256']==sha256_file(path) and obj['seed']==seed and obj['kind']==kind
        model=MatchedDecoder()
        model.load_state_dict(obj['decoder'],strict=True)
        model=model.eval().cuda()
        loc=model.local
    else:loc,inf=localnet(seed)
    ds=dataset(k,ck['preprocessing'])
    memo={}
    def store(key):
        def hook(m,x,y):
            memo[key]=y
        return hook
    for i in [2,3]:
        blk=base.modules_by_stage[str(i)] if kind=='A3' else getattr(base.backbone,f'layer{i}')
        blk.register_forward_hook(store('f'+str(i)))
        if not matched:
            blk.spatial_norm.register_forward_hook(store('u'+str(i)))
            if i==3:blk.spatial_mamba.register_forward_hook(store('g3'))
    out=defaultdict(list)
    # 原版 B4 使用归档的 4 幅批次，同接口定位采用训练特征提取时的 8 幅批次。
    # 二值掩膜的 0.5 阈值会放大跨批次卷积的数值差异，严格比对原归档。
    for bt in DataLoader(ds,batch_size=(8 if matched else 4),shuffle=False):
        x=bt['image'].cuda()
        memo.clear()
        z=base(x)
        gray,v=image_fields(x)
        f=memo['f2']
        if matched:
            q=model(f.flatten(2).transpose(1,2),memo['f3'].flatten(2).transpose(1,2),gray).sigmoid()
        else:
            q=loc.locate(memo['u2'],memo['u3'],memo['g3'],gray).sigmoid()
        mask=loc.binary_mask(q,v)
        d=loc.from_mask(mask,gray,v)
        values=dict(base=z,features=d,local=loc.score(d),mask=mask,valid=v,gray=gray)
        if not matched:
            values.update(global32=f.mean((2,3)),roi32=pool(f,mask))
            if k=='train':
                gt=F.avg_pool2d(bt['mask_coverage'][:,:1].cuda(),4)
                gtmask=loc.binary_mask(gt,v)
                values.update(marked=loc.from_mask(gtmask,gray,v),roi_true=pool(f,gtmask))
        if k!='train':assert 'mask_coverage' not in bt
        for key,t in values.items():out[key].append(t.cpu())
    result={a:torch.cat(b) for a,b in out.items()}
    assert all(torch.isfinite(v).all() for v in result.values())
    return ds,result,loc.cpu()
# 组间只改变列的选择。索引从零开始，10 和 12 对应正文第 11、13 项。
SUB={'size3':[0,1,2],'shape8':list(range(8)),'echo6':list(range(8,14)),
     'omit_outer12':[i for i in range(14) if i not in (10,12)],'inner2':[8,9],
     'inner_outer4':[8,9,10,12],'full14':list(range(14))}
def fit_heads(ds,d,seed):
    y=np.array(col(ds.rows))
    ids=[v['patient_id'] for v in ds.rows]
    heads={}
    for name in list(SUB)+['global32','roi32']:
        if name in SUB: a,b=[d[c][:,SUB[name]] for c in ('features','marked')]
        else:a,b=d[name],d['roi_true'] if name=='roi32' else d[name]
        z,lr=fit_head(torch.cat((a,b)).numpy().astype(float),y,ids,seed)
        heads[name]=dict(mean=z.mean_.tolist(),scale=z.scale_.tolist(),weight=lr.coef_[0].tolist(),bias=float(lr.intercept_[0]))
    return heads
def readhead(name,head,d):
    v=d['features'][:,SUB[name]] if name in SUB else d[name]
    x=(v.numpy().astype(float)-np.array(head['mean']))/np.maximum(1e-6,head['scale'])
    return torch.tensor(x@np.array(head['weight'])+head['bias'],dtype=torch.float32).view(-1,1)
def scores(ds,d,local):
    return records(ds,(d['base']+0.5*local).sigmoid().flatten().numpy())
def quality(k,ds,d):
    truth=mask_for_eval(k,ds)
    m=d['mask']
    den=(truth+m).sum((1,2,3)).clamp_min(1e-8)
    dice=(2*(truth*m).sum((1,2,3))/den).numpy()
    return dice
def stress(seed,k,ds,d,loc,out,thr,dice):
    valid=(d['valid']>.5).float()
    ann=annotations(k)
    orig=d['mask']
    details=[]
    stats=[]
    for mode,m in variants(orig,valid):
        empty=(m.sum((1,2,3))==0)
        curr=torch.where(empty[:,None,None,None],orig,m)
        desc=loc.from_mask(curr,d['gray'],valid)
        local=loc.score(desc)
        z=(local-d['local']).abs().flatten().numpy()
        changes=(desc-d['features']).abs().numpy()
        overlap=(2*(curr*orig).sum((1,2,3))/(curr+orig).sum((1,2,3))).numpy()
        assert np.isfinite(changes).all()
        if mode!='original':
            stats+=output(out,seed,k,mode,scores(ds,d,local),thr)
        for i,v in enumerate(ds.rows):
            occ=float(ann[v['image_id']]['occupancy'])
            details.append(dict(image_id=v['image_id'],patient_id=v['patient_id'],label=v['label'],
                occupancy=occ,stratum=group(occ),mode=mode,empty_fallback=int(empty[i]),
                ref_dice=float(dice[i]),overlap_original=float(overlap[i]),abs_dz=float(z[i]),
                local=float(local[i,0]),**{f'abs_d{j+1}':float(w) for j,w in enumerate(changes[i])}))
    write_csv(out/k/'mask_sensitivity.csv',details)
    return stats
