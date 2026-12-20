"""逐项展开表格计算。运行 python tools/trace_tables.py，输出至 runs 下的新目录。"""
from pathlib import Path
from datetime import datetime
from statistics import mean
import csv, sys

def generate(dest, computed=None):
    prev=sys.argv
    sys.argv=['verify.py']+(['--recomputed',str(computed)] if computed else [])
    try:
        import verify as v
    finally:
        sys.argv=prev
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):raise FileExistsError(dest)
    names={'auc':'AUROC','ap':'AP','sen':'敏感度（%）','spe':'特异度（%）','f1':'F1（%）','ms':'平均耗时（ms）','比例%':'恶性比例（%）'}
    result={}
    for table,lab,metric,paper,actual,origin,ok in v.out:
        if ok!='一致':raise ValueError((table,lab,metric,paper,actual))
        src='data.csv'
        if table=='5-1':
            row=v.samples[lab]; n=int(row['N']); pos=int(row['pos'])
            calc={'良性':f'{n} − {pos}','恶性':f'恶性图像数 {pos}','总计':f'图像数 {n}','比例%':f'{pos} ÷ {n} × 100'}[metric]
            src='samples.csv'
        elif metric=='ms':
            code=origin.split('/')[-1]
            where=[i for i,q in enumerate(v.timing,2) if q['ok']=='1' and q['method']==code]
            calc=f'{code} 共 {len(where)} 个有效耗时取算术平均'
            src='timing.csv'
        elif metric=='耗时倍数':
            code=origin.split('/')[1].split()[0]
            calc=f'{v.time(code):.12g} ÷ {v.time("H14"):.12g}'
            src='timing.csv'
        elif metric=='AP 增量':
            code=origin.split('/')[1].split()[0]
            a=mean(mean(float(r['ap']) for r in v.data if r['dataset']==ds and r['tab']=='56' and r['model']==code) for ds in ['BUS-BRA','BUSI'])
            calc=f'{a:.12g} − {v.a3:.12g}（A3）'
        else:
            key='auc' if metric=='AUROC' else metric.lower()
            tab,model=origin.split('/')
            dsets=['BUS-BRA','BUSI'] if table not in ('5-3','5-8') else [lab.split()[-2]]
            parts=[]
            for ds in dsets:
                rows=sorted([q for q in v.data if q['dataset']==ds and q['tab']==tab and q['model']==model],key=lambda q:['重复一','重复二','重复三'].index(q['重复实验']))
                vals=[float(q[key]) for q in rows]
                part=' + '.join(f'{x:.12g}' for x in vals)
                parts.append((ds,mean(vals),f'{ds}（{part}）÷ {len(vals)}' if len(vals)>1 else f'{ds} {part}'))
            calc='；'.join(p[2] for p in parts)
            if len(parts)==2:calc+=f'；两组均值等权（{parts[0][1]:.12g} + {parts[1][1]:.12g}）÷ 2'
            if key in ('sen','spe','f1'):calc+=' × 100'
        result.setdefault(table,[]).append([lab,names.get(metric,metric),paper,actual,calc,src,origin,ok])
    for key,rows in result.items():
        with (dest/('表'+key+'_计算明细.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
            w=csv.writer(fp)
            w.writerow(['行名','指标','论文值','复算值','计算过程（依次为重复一、重复二、重复三，按实际次数）','输入记录','表内代码/模型','核对'])
            w.writerows(rows)
    print('核对通过',sum(map(len,result.values())),'项',dest)

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    generate(root/'runs'/('trace_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')),Path(sys.argv[1]) if len(sys.argv)>1 else None)
