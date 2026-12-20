"""只检查可移植部分，离线运行，不加载深度学习框架。"""
import ast, csv, sys, subprocess
from pathlib import Path
from collections import Counter
from cutoff import median
repo=Path(__file__).resolve().parents[1]
def read(name):
    with (repo/'records'/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def main():
    if not __debug__:raise RuntimeError('请使用普通 python 运行')
    for tree in ('src','tools'):
        for f in (repo/tree).rglob('*.py'):
            ast.parse(f.read_text(encoding='utf8'),filename=str(f))
    sample=[dict(image_id=i,patient_id=k,occupancy=x) for i,(k,x) in enumerate([('a',0.1),('a',0.2),('a',0.3),('b',0.4),('c',0.5)])]
    assert median(sample)==0.4
    e=read('epochs.csv')
    runs=Counter((r['family'],r['run'])for r in e)
    env=read('environments.csv')
    assert len(runs)==len(env)==43 and len(e)==6450
    assert all(runs[r['family'],r['run']]==int(r['epochs']) for r in env)
    for key in runs:
        assert sorted(int(r['epoch']) for r in e if (r['family'],r['run'])==key)==list(range(150))
    print('Training histories:',len(runs),'Epochs:',len(e),flush=True)
    subprocess.run([sys.executable,str(repo/'tools/verify.py')],check=True)
if __name__=='__main__':main()
