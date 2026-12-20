"""只改变进入逻辑回归的列，固定原 B4 的主干、定位器、掩膜和融合权重。
第11、13项分别使用内部与外环、后方与外环的均值差。去掉这两列仅检验
这两个显式对比量的增量，主干、解码器仍可以利用图像上下文。
"""
import sys
from pathlib import Path
import numpy as np
import torch
from paired_local import ROOT,HOME,DATA,original,score_rows,fit_head
from local_morphology import LocalMorphology
from utils.io import read_csv,read_json,write_csv,write_json,sha256_file
from utils.metrics import metrics_from_rows

@torch.inference_mode()
def extract(model,cache,split,source):
    data=torch.load(cache/(split+'.pth'),weights_only=True,map_location='cpu')
    assert data['source_sha256']==source
    manifest=DATA/(split+'.csv')
    assert data['fingerprint']['manifest_sha256']==sha256_file(manifest)
    rows=read_csv(manifest)
    assert data['ids']==[r['patient_id'] for r in rows]
    assert data['image_ids']==[r['image_id'] for r in rows]
    assert data['labels'].ravel().tolist()==[int(r['label']) for r in rows]
    assert ('coverage' in data)==(split=='train')
    pred,gt=[],[]
    for i in range(0,len(rows),32):
        ix=slice(i,i+32)
        f,u,g,gray,v=(data[k][ix].cuda() for k in ('fine','spatial_u','spatial_context','gray','valid'))
        q=model.locate(f,u,g,gray).sigmoid()
        pred.append(model.describe(q,gray,v).cpu())
        if split=='train':
            gt.append(model.describe(data['coverage'][ix,:1].cuda(),gray,v).cpu())
    x=torch.cat(pred+gt).numpy()
    assert np.isfinite(x).all() and x.shape==((2606,14) if split=='train' else (191,14))
    return x,{k:data[k] for k in ('ids','labels','base')}

@torch.inference_mode()
def run(seed,root):
    out=root/str(seed)
    out.mkdir()
    src=HOME/('ch4-evidence.Yyjx3H55' if seed==17 else f'seed{seed}-replication')
    cache=src/('multi-cache' if seed==17 else 'cache')
    stored=src/('morph-results/s17' if seed==17 else 'morph')/'morph_dynamic'
    path=stored/'classifier.pth'
    assert sha256_file(path)==read_json(stored/'inference.json')['checkpoint_sha256']
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['source_sha256']==sha256_file(original('A3',seed))
    prefix='modules_by_stage.3.local_evidence.'
    net=LocalMorphology(42,85,True).eval()
    net.load_state_dict({k[len(prefix):]:v for k,v in ck['model_state_dict'].items() if k.startswith(prefix)},strict=True)
    net.cuda()
    x,tr=extract(net,cache,'train',ck['source_sha256'])
    v,va=extract(net,cache,'val',ck['source_sha256'])
    assert set(tr['ids']).isdisjoint(va['ids'])
    ref={r['patient_id']:float(r['probability']) for r in read_csv(stored/'validation.csv')}
    summary=[]; params={}
    # 训练集中每个患者等权。按同一协议在各子集重拟合，避免把单纯置零当作消融。
    for k,cols in [('global',[]),('size',range(3)),('shape',range(8)),('echo',range(8,14)),
                   ('without_ring_contrasts',[i for i in range(14) if i not in (10,12)]),('all14',range(14))]:
        cols=list(cols)
        loc=torch.zeros_like(va['base'])
        if cols:
            scaler,lr=fit_head(x[:,cols],tr['labels'].numpy().ravel(),tr['ids'],seed)
            loc=torch.tensor(lr.decision_function(scaler.transform(v[:,cols])),dtype=torch.float32)[:,None]
            params[k]=dict(features=[i+1 for i in cols],coef=lr.coef_[0].tolist(),bias=lr.intercept_[0],
                           mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist())
        rows=score_rows(va,va['base']+0.5*loc)
        if k=='all14':
            err=max(abs(r['probability']-ref[r['patient_id']]) for r in rows)
            print('REFIT_MAX_ERROR',seed,err,flush=True)
            assert err<2e-5
        stat=metrics_from_rows(rows)
        summary.append(dict(seed=seed,method=k,auroc=stat['auroc'],ap=stat['ap']))
        write_csv(out/(k+'.csv'),rows)
    write_json(out/'refit.json',dict(max_error=err,regressions=params,sha=sha256_file(path)))
    write_csv(out/'results.csv',summary)
    print(seed,[(r['method'],round(r['auroc'],4),round(r['ap'],4)) for r in summary],flush=True)

if __name__=='__main__':
    assert sys.argv[1].isalnum()
    dest=ROOT/'runs'/sys.argv[1]
    dest.mkdir(exist_ok=False)
    for s in [17,7,27]:run(s,dest)
    (dest/'SUCCESS').write_text('Development validation only')
