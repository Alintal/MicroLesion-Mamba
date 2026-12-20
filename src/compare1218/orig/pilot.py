"""BUS-BRA 真实训练/验证首轮。保留原 150 轮调度，仅验证运行、资源和梯度。"""
import json, sys, os, time, hashlib, math
from pathlib import Path
from train import fit
from utils.io import read_json,write_json
from utils.checkpoint import restore_model
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
GROUPS={
    'Gshare':([2,3],'shared','mamba'),
    'C1':([2,3],'gated','conv'),
    # S34 将第二级移动到第四级，S24 将第三级移动到第四级。两组均保留两个完整门控模块。
    'S34':([3,4],'gated','mamba'),
    'S24':([2,4],'gated','mamba'),
    'S4':([4],'gated','mamba'),
    'S2':([2],'gated','mamba'),
    'S3':([3],'gated','mamba'),
    'R':([], 'gated','mamba'),
    'A3':([2,3],'gated','mamba'),
    'A2':([2,3],'fixed','mamba'),
    'A0':([2,3],'spatial','mamba'),
}
def config(name, seed, run_dir):
    st,fg,op=GROUPS[name]
    cfg=read_json(HERE/'protocol.json')
    # 使用已有归一化参数。试运行清单只含训练与验证，禁止调用测试集评价。
    cfg['data'].pop('test_manifest',None)
    cfg['training']['seed']=int(seed)
    cfg['model'].update(stages=st,fusion=fg,sequence_op=op,local_mode='none',backend='torch')
    cfg['output_dir']=str(run_dir)
    assert cfg['training']['epochs']==150
    return cfg

def pilot(tag, groups):
    if not tag.replace('_','').isalnum(): raise ValueError(tag)
    out=ROOT/'runs'/tag
    out.mkdir(parents=True, exist_ok=False)
    results=[]
    for name in groups:
        path=out/name
        cfg=config(name,17,path)
        f=out/(name+'.json')
        write_json(f,cfg)
        print("START",name,time.ctime(),flush=True)
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        fit(str(f),stop_after=1)
        ev=json.loads((path/'history.jsonl').read_text().strip())
        meta=read_json(path/'environment.json')
        assert ev['training']['samples']==744 and ev['validation']['n']==107
        assert ev['training']['updates']>0 and math.isfinite(ev['training']['loss'])
        assert set(read_json(path/'data_audit.json'))=={'train','val'}
        net, ck=restore_model(path/'best.pth','cpu')
        assert all(torch.isfinite(p).all() for p in net.parameters())
        results.append(dict(group=name,seed=17,epochs=1,seconds=ev['seconds'],
            total_sec=time.monotonic()-started,params=meta['trainable_parameters'],
            peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20),
            updates=ev['training']['updates'],amp_skips=ev['training']['amp_overflow_skips'],
            training_loss=ev['training']['loss'],validated_patients=ev['validation']['n']))
        write_json(out/'timing.json',results)
        print("PILOT_OK",results[-1],flush=True)
        del net,ck
    (out/'SUCCESS').write_text('training+validation only')
if __name__=='__main__':
    pilot(sys.argv[1],sys.argv[2:] or ['Gshare','C1','S4','S2','S3'])
