"""读入主干的真实 pilot 配置映射，生成独立的训练 JSON。不会启动训练。"""
from pathlib import Path
import json,ast,argparse
root=Path(__file__).resolve().parents[1]
core=root/'src/validation1214/src'
tree=ast.parse((core/'pilot.py').read_text(encoding='utf-8'))
groups=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='GROUPS'))
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,default=root/'data/busbra')
parser.add_argument('--out',type=Path,default=root/'runs/configs')
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=False)
for name,(stages,fusion,op) in groups.items():
    for seed in (17,7,27):
        cfg=json.loads((core/'protocol.json').read_text(encoding='utf-8'))
        cfg['model'].update(stages=stages,fusion=fusion,sequence_op=op,local_mode='none',backend='torch')
        cfg['training']['seed']=seed
        cfg['data']={k:str(args.data.resolve()/Path(v).name) for k,v in cfg['data'].items() if k!='test_manifest'}
        tag=name+'_'+{17:'重复一',7:'重复二',27:'重复三'}[seed]
        cfg['output_dir']=str(root/'runs/main'/tag)
        (args.out/(tag+'.json')).write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding='utf8')
print(len(groups)*3,'configs in',args.out)
