"""固定正式 B4 权重与其原验证阈值，对验证预测掩膜施加 1 格扰动。只读训练及验证资料。
分组参考标注仅用于离线计算占比，不参与 q、M、14 项或推理。"""
from pathlib import Path
import numpy as np
from collections import Counter
from utils.io import read_csv,read_json,write_csv,write_json,sha256_file
from utils.metrics import metrics_from_rows,binary_metrics
from local_morphology import LocalMorphology
from paired_local import HOME,ROOT,DATA,score_rows,original
import torch,sys
from torch.nn import functional as F

def occupancy_cut():
    rows=read_csv(DATA/'train_auxiliary_masks.csv')
    cnt=Counter(r['patient_id'] for r in rows)
    assert len(cnt)==744 and len(rows)==1303
    cum=0
    for r in sorted(rows,key=lambda r:float(r['occupancy'])):
        cum+=1/cnt[r['patient_id']]
        if cum>=len(cnt)/4:
            return float(r['occupancy'])

def variants(m,v):
    # 用零补边后平移，不使用循环位移。侵蚀后若为空则保留原预测，并单列回退数。
    pad=F.pad(m,(1,1,1,1))
    yield 'original',m
    yield 'erode1',1-F.max_pool2d(1-pad,3,1)
    yield 'dilate1',F.max_pool2d(pad,3,1)*v
    yield 'left1',pad[:,:,1:-1,2:]*v
    yield 'right1',pad[:,:,1:-1,:-2]*v
    yield 'up1',pad[:,:,2:,1:-1]*v
    yield 'down1',pad[:,:,:-2,1:-1]*v

@torch.no_grad()
def run(seed,tag):
    out=ROOT/'runs'/tag/str(seed)
    out.mkdir(parents=True,exist_ok=False)
    src=HOME/('ch4-evidence.Yyjx3H55' if seed==17 else f'seed{seed}-replication')
    cache=src/('multi-cache' if seed==17 else 'cache')/'val.pth'
    stored=src/('morph-results/s17' if seed==17 else 'morph')/'morph_dynamic'
    chk=stored/'classifier.pth'
    assert sha256_file(chk)==read_json(stored/'inference.json')['checkpoint_sha256']
    d=torch.load(cache,weights_only=True,map_location='cpu')
    ck=torch.load(chk,weights_only=True,map_location='cpu')
    assert d['source_sha256']==ck['source_sha256']==sha256_file(original('A3',seed))
    assert d['fingerprint']['manifest_sha256']==sha256_file(DATA/'val.csv')
    assert len(d['ids'])==191 and len(set(d['ids']))==107
    assert 'coverage' not in d
    val=read_csv(DATA/'val.csv')
    assert d['image_ids']==[r['image_id'] for r in val] and d['ids']==[r['patient_id'] for r in val]
    assert d['labels'].ravel().tolist()==[int(r['label']) for r in val]
    prefix='modules_by_stage.3.local_evidence.'
    net=LocalMorphology(42,85,True).eval()
    net.load_state_dict({k[len(prefix):]:v for k,v in ck['model_state_dict'].items() if k.startswith(prefix)},strict=True)
    q=torch.cat([net.locate(*(d[k][i:i+16] for k in ('fine','spatial_u','spatial_context','gray'))).sigmoid()
                 for i in range(0,len(val),16)])
    v=(d['valid']>0.5).float()
    mask=net.binary_mask(q,v)
    base=d['base']
    threshold=ck['threshold']
    gt={r['image_id']:float(r['occupancy']) for r in read_csv(DATA/'val_auxiliary_masks.csv')}
    cutoff=occupancy_cut()
    low=np.array([gt[k]<=cutoff for k in d['image_ids']])
    assert low.sum()==39 and int(d['labels'].ravel()[low].sum())==2
    summary=[]
    detail={}
    for mode,raw in variants(mask,v):
        empty=raw.sum((1,2,3))==0
        curr=torch.where(empty[:,None,None,None],mask,raw)
        X=net.from_mask(curr,d['gray'],v)
        local=net.score(X)
        fused=base+0.5*local
        patients=score_rows(d,fused)
        if mode=='original':
            origin=local
            ref={r['patient_id']:float(r['probability']) for r in read_csv(stored/'validation.csv')}
            assert len(ref)==len(patients)
            replay=max(abs(r['probability']-ref[r['patient_id']]) for r in patients)
            assert replay<2e-5, replay
            print('REPLAY_OK',seed,replay,flush=True)
        assert torch.isfinite(X).all()
        detail[mode+'_measurements']=X.numpy()
        detail[mode+'_scores']=fused.numpy().ravel()
        dz=(local-origin).abs().ravel().numpy()
        overlap=(2*(curr*mask).sum((1,2,3))/(curr+mask).sum((1,2,3))).mean()
        summary.append(dict(seed=seed,mode=mode,replay_max_abs_error=replay,empty_fallback=int(empty.sum()),
            mask_dice_to_original=float(overlap),mean_abs_delta_local=float(dz.mean()),low_mean_abs_delta_local=float(dz[low].mean()),
            **metrics_from_rows(patients,threshold)))
        write_csv(out/(mode+'.csv'),patients)
    np.savez_compressed(out/'image_detail.npz',image=d['image_ids'],low=low,**detail)
    write_csv(out/'sensitivity.csv',summary)
    print('ROBUST_OK',seed,flush=True)

if __name__=='__main__':
    assert sys.argv[1].isalnum()
    for k in (17,7,27):run(k,sys.argv[1])
    (ROOT/'runs'/sys.argv[1]/'SUCCESS').write_text('Original B4; validation only')
