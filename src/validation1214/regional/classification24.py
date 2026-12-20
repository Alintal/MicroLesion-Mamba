"""统一在原始数据节点评价。只接收训练已结束且验证摘要能复核的 checkpoint。
不把评估结果回传训练脚本。新增对照、原始主干和 A0、A2、A3 全部使用同精度推理。"""
from frozen_eval import *
from torch.utils.data import DataLoader
import argparse,json
names={'R':'carrier','A0':'A0_spatial','A2':'A2_parallel_fixed','A3':'A3_parallel_gated'}
def where(tag):
    name,seed=tag.split('_')
    if name=='A3' or (name in names and int(seed)!=27):
        if seed=='17':p=HOME/'medmambaMAE'/'runs'/(names[name]+'_seed17')
        else:p=HOME/f'seed{seed}-replication'/'runs'/names[name]
        return p,True
    return ROOT/'formal'/tag,False
def execute(tag,dest):
    folder,legacy=where(tag)
    name,seed=tag.split('_');seed=int(seed)
    out=dest/tag
    if not legacy:
        done=read_json(folder/'COMPLETE.json')
        assert done['epochs']==150 and done['cfg']==sha256_file(ROOT/'frozen'/(tag+'.json'))
    ds=read_json(folder/'inference.json')
    ck=folder/'best.pth'
    assert sha256_file(ck)==ds['checkpoint_sha256']
    if (out/'COMPLETE.json').is_file():
        assert read_json(out/'COMPLETE.json')['best']==ds['checkpoint_sha256']
        return
    out.mkdir(parents=True, exist_ok=True)
    hist=[json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
    assert [x['epoch'] for x in hist]==list(range(150))
    assert ds['seed']==seed and ds['amp']
    seed_everything(seed)
    model,state=restore_model(ck,'cuda',backend='torch')
    assert state['epoch']==ds['best_epoch'] and state['config']['training']['seed']==seed
    assert state['data_fingerprints']['train']['manifest_sha256']==sha256_file(SPLITS['train'])
    assert state['data_fingerprints']['val']['manifest_sha256']==sha256_file(SPLITS['val'])
    assert model.config.local_mode=='none'
    from pilot import GROUPS
    stage,gate,op=GROUPS[name]
    assert model.config.stages==stage and model.config.sequence_op==op
    if name!='R':assert model.config.fusion==gate
    stats=[]
    for k in ('test','external'):
        data=dataset(k,ds['preprocessing'])
        # 与正式主干验证步骤对齐。阈值来自内部验证集，仅评估过程中使用。
        rows=predict_rows(model,DataLoader(data,batch_size=2,shuffle=False),torch.device('cuda'),amp=True)
        stats+=output(out,seed,k,name,rows,ds['threshold'])
        if k=='test' and legacy:
            ref=folder/'table57_test/image_predictions.csv'
            if ref.exists():
                lookup={v['image_id']:float(v['probability']) for v in read_csv(ref)}
                maxerr=max(abs(v['probability']-lookup[v['image_id']]) for v in rows)
                print('legacy replay',tag,maxerr,flush=True)
                assert maxerr<1e-4
    write_csv(out/'metrics.csv',stats)
    write_json(out/'COMPLETE.json',dict(best=ds['checkpoint_sha256'],legacy=legacy,seed=seed,
               params=sum(v.numel() for v in model.parameters()),metrics=sha256_file(out/'metrics.csv')))
    print('EVALUATED',tag,time.ctime(),flush=True)
if __name__=='__main__':
    import sys
    dest=ROOT/'studies'/'main24'
    for tag in sys.argv[1:]:execute(tag,dest)
