"""先在训练集拟合、验证集定阈值并锁定文件，再统一对两个已用队列评价，不作测试集调参。"""
import sys,time
from frozen_eval import *
def original_study(seed,dest):
    out=dest/f'original_{seed}'
    out.mkdir(parents=True,exist_ok=False)
    base,stored=source(seed)
    print('ORIGINAL',seed,time.ctime(),flush=True)
    tr,d,_=representation('A3',seed,'train')
    heads=fit_heads(tr,d,seed)
    del d
    write_json(out/'heads.json',heads)
    inf=read_json(stored/'inference.json')
    thresholds={}
    summary=[]
    for k in ['val','test','external']:
        if k!='val':
            lock=read_json(out/'LOCK.json')
            assert sha256_file(out/'heads.json')==lock['heads']
            assert thresholds==lock['thresholds']
        ds,d,loc=representation('A3',seed,k)
        if k!='external':
            assert set(i['patient_id'] for i in tr.rows).isdisjoint(i['patient_id'] for i in ds.rows)
        choices={'A3':torch.zeros_like(d['local']),'B4':d['local']}
        for name,head in heads.items():choices[name]=readhead(name,head,d)
        # 与正式评分器在同一预测轮廓上逐图比较，防止误用了排序、尺度或标注。
        err=float((choices['full14']-choices['B4']).abs().max())
        print('CHECK_14',seed,k,err,flush=True)
        assert err<1e-3
        for name,local in choices.items():
            rows=scores(ds,d,local)
            if k=='val':
                thresholds[name]=select_youden_threshold(aggregate_patients(rows))
                if name=='B4':thresholds[name]=inf['threshold']
            if name=='B4' and k!='external':
                ref=read_csv(stored/'validation.csv' if k=='val' else base/'heldout'/f'morph_dynamic_{seed}.csv')
                reference={x['patient_id']:float(x['probability']) for x in ref}
                replay=max(abs(x['probability']-reference[x['patient_id']]) for x in aggregate_patients(rows))
                print('CHECK_ARCHIVE',seed,k,replay,flush=True)
                assert replay<2e-5
            summary+=output(out,seed,k,name,rows,thresholds[name])
        if k=='val':
            write_json(out/'LOCK.json',dict(heads=sha256_file(out/'heads.json'),thresholds=thresholds,seed=seed,
                cohorts=CUT,protocol=sha256_file(ROOT/'protocol14.md'),base=sha256_file(original('A3',seed)),b4=inf['checkpoint_sha256']))
        # 评分结束后才计算标注轮廓质量，不作为推理输入。
        dice=quality(k,ds,d)
        summary+=stress(seed,k,ds,d,loc,out,inf['threshold'],dice)
        print('SPLIT_OK',seed,k,len(ds),flush=True)
        write_csv(out/'metrics.csv',summary)
    write_json(out/'COMPLETE.json',dict(seed=seed,rows=len(summary),digest=sha256_file(out/'metrics.csv')))
def matched(seed,dest):
    assert (ROOT/'runs'/f'pair{seed}'/'SUCCESS').exists()
    for kind in ['R','A3']:
        out=dest/f'matched_{kind}_{seed}'
        out.mkdir(parents=True,exist_ok=False)
        cache=ROOT/'runs'/f'pair{seed}'/kind
        print('MATCHED',seed,kind,time.ctime(),flush=True)
        thresholds={}; summary=[]
        for k in ['val','test','external']:
            if k!='val':
                lock=read_json(out/'LOCK.json')
                assert lock['thresholds']==thresholds and lock['decoder']==sha256_file(cache/'matched_decoder.pth')
            ds,d,loc=representation(kind,seed,k,matched=True)
            for name,local in [(kind,torch.zeros_like(d['local'])),(kind+'_L',d['local'])]:
                rows=scores(ds,d,local)
                if k=='val':
                    pts=aggregate_patients(rows)
                    ref={i['patient_id']:float(i['probability']) for i in read_csv(cache/('base.csv' if name==kind else 'all14.csv'))}
                    err=max(abs(x['probability']-ref[x['patient_id']]) for x in pts)
                    print('MATCHED_PARITY',kind,name,seed,err,flush=True)
                    assert err<2e-5
                    thresholds[name]=select_youden_threshold(pts)
                summary+=output(out,seed,k,name,rows,thresholds[name])
            if k=='val':write_json(out/'LOCK.json',dict(thresholds=thresholds,decoder=sha256_file(cache/'matched_decoder.pth')))
            dice=quality(k,ds,d)
            write_csv(out/k/'locator_dice.csv',[dict(image_id=v['image_id'],dice=float(x),stratum=group(float(q['occupancy'])))
                for v,x,q in zip(ds.rows,dice,rows)])
            write_csv(out/'metrics.csv',summary)
        write_json(out/'COMPLETE.json',dict(seed=seed,rows=len(summary),digest=sha256_file(out/'metrics.csv')))
if __name__=='__main__':
    op,tag=sys.argv[1:3]
    assert tag.isalnum() and op in ('original','matched')
    for seed in map(int,sys.argv[3:]):
        seed_everything(seed)
        (original_study if op=='original' else matched)(seed,ROOT/'studies'/tag)
    print('FINISHED',op,tag,flush=True)
